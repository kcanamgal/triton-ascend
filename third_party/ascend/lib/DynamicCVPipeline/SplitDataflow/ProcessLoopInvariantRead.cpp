/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "ascend/include/DynamicCVPipeline/SplitDataflow/ProcessLoopInvariantRead.h"

#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "ascend/include/DynamicCVPipeline/SplitDataflow/Utils.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#include <optional>

#define DEBUG_TYPE "process-loop-invariant-read"
#define LOG_DEBUG(...)                                                         \
  LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] " << __VA_ARGS__ << "\n")

using namespace mlir;
using namespace mlir::triton;

namespace {

/// ssbuffer.transfer_id attached by InterCoreTransferAndSync.
static std::optional<int> getTransferId(Operation *op) {
  if (auto attr = op->getAttrOfType<IntegerAttr>(CVPipeline::kTransferId))
    return static_cast<int>(attr.getInt());
  return std::nullopt;
}

static void tagCubeSide(Operation *op, Attribute blockId) {
  op->setAttr(CVPipeline::kCoreType,
              StringAttr::get(op->getContext(), CVPipeline::kCoreTypeCube));
  if (blockId)
    op->setAttr(CVPipeline::kBlockId, blockId);
}

/// View-like ops that carry the received value without reading it.
static bool isTransparentViewOp(Operation *op) {
  return CVPipeline::isViewLike(op) ||
         isa<bufferization::ToTensorOp, tensor::CastOp>(op);
}

static Value findReceiveTensor(Operation *anchor, int transferId) {
  for (Operation *next = anchor->getNextNode(); next;
       next = next->getNextNode()) {
    auto nextTransferId = getTransferId(next);
    if (!nextTransferId || *nextTransferId != transferId)
      return Value();
    if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(next))
      return toTensor.getResult();
    if (!isTransparentViewOp(next))
      return Value();
  }
  return Value();
}

/// DFS along the receive chain. View-like ops are crossed.
static Operation *findConsumerInLoop(Value receive, scf::ForOp loop) {
  if (!receive)
    return nullptr;
  llvm::DenseSet<Value> visited;
  Value value = receive;
  while (value) {
    if (!visited.insert(value).second)
      return nullptr;
    // A branch before the consumer makes the insertion point ambiguous.
    if (!value.hasOneUse())
      return nullptr;
    Operation *user = *value.user_begin();
    if (isTransparentViewOp(user)) {
      if (user->getNumResults() != 1)
        return nullptr;
      value = user->getResult(0);
      continue;
    }
    // A yield forwards the value; it does not consume it.
    if (user->hasTrait<OpTrait::IsTerminator>())
      return nullptr;
    return loop->isAncestor(user) ? user : nullptr;
  }
  return nullptr;
}

/// A wait guarded by the first execution of the outer block would be consumed
/// once per inner iteration when the consumer sits inside another loop.
static bool isInsideNestedLoop(Operation *op, Operation *outerLoop) {
  for (Operation *parent = op->getParentOp();
       parent && parent != outerLoop; parent = parent->getParentOp()) {
    if (isa<scf::ForOp, scf::WhileOp>(parent))
      return true;
  }
  return false;
}

/// The ssbuffer block that owns \p op: the direct child of the loop body that
/// contains it. At this stage the loop body is still flat, but the consumer may
/// already be nested in a regular scf.if. CreateIfOps later groups the direct
/// children by block id and wraps each group into an ssbuffer.if, so the guard
/// is inserted in front of this child and tagged with its id. That keeps it
/// inside the same ssbuffer.if as the consumer and, unlike an insertion inside
/// a nested branch, guarantees that the first-execution counter matches the
/// execution of the block that contains the consumer.
static Operation *getConsumerBlockRoot(Operation *consumer, scf::ForOp loop) {
  Operation *child = consumer;
  while (child && child->getParentOp() != loop.getOperation())
    child = child->getParentOp();
  return child;
}

/// Rebuilding the entry condition is only safe for a positive-step scf.for.
/// The scf.while built by UpdateLoopIterTimes continues while a block counter
/// is below the upper bound, so the counter starts at lowerBound exactly when
/// the for loop enters. A negative step would break that correspondence.
static bool canSinkIntoFor(scf::ForOp loop) {
  APInt step;
  return matchPattern(loop.getStep(), m_ConstantInt(&step)) &&
         step.isStrictlyPositive();
}

/// "The for loop body never runs": lowerBound >= upperBound. Once the loop is
/// converted into an scf.while, every block counter starts at lowerBound and
/// the loop continues while at least one counter is still below upperBound, so
/// this is exactly the negated entry condition of the while loop.
static Value buildLoopNeverEntersCondition(OpBuilder &builder,
                                           scf::ForOp loop,
                                           Attribute blockId) {
  auto cmp = builder.create<arith::CmpIOp>(
      loop.getLoc(), arith::CmpIPredicate::sge, loop.getLowerBound(),
      loop.getUpperBound());
  tagCubeSide(cmp.getOperation(), blockId);
  // The legacy control-flow scheme extends the for loop upper bound after
  // SplitDataflow. Mark the comparison with the main loop id so the extension
  // can retarget it to the extended bound; otherwise a zero-trip loop would
  // consume the wait here and again on its first extended iteration.
  if (Attribute loopId = loop->getAttr(CVPipeline::kMainLoop))
    cmp->setAttr(CVPipeline::kLoopInvariantReadFallback, loopId);
  return cmp.getResult();
}

/// "The ssbuffer block executes for the first time". CreateIfOps moves this
/// comparison into the consumer's ssbuffer.if; UpdateLoopIterTimes then
/// rewrites the induction variable to the block counter, which AddControlFlow
/// Condition initialises with lowerBound. The guard therefore survives the
/// for -> while rewrite as `blockCounter == blockCounterInit`.
static Value buildFirstExecutionCondition(OpBuilder &builder,
                                          scf::ForOp loop,
                                          Attribute blockId) {
  auto cmp = builder.create<arith::CmpIOp>(
      loop.getLoc(), arith::CmpIPredicate::eq, loop.getInductionVar(),
      loop.getLowerBound());
  tagCubeSide(cmp.getOperation(), blockId);
  return cmp.getResult();
}

/// True when \p scope has another wait on the channel of \p wait. A channel
/// hands out its tokens in the order the waits are reached, so every wait on it
/// consumes one token of the stream. Sinking \p wait into the loop defers it
/// behind the waits that come first, and the consumer of the token \p wait was
/// meant to take is then taken by one of them: the handshake shifts by one and
/// the data read is stale. Only a channel this scope waits on exactly once can
/// have that single wait sunk.
static bool isChannelSharedInScope(scope::ScopeOp scope,
                                   hivm::SyncBlockWaitOp wait) {
  auto flag = wait.getStaticFlagId();
  if (!flag)
    return true;
  bool shared = false;
  scope.walk([&](hivm::SyncBlockWaitOp other) {
    if (other.getOperation() == wait.getOperation())
      return;
    auto otherFlag = other.getStaticFlagId();
    if (!otherFlag || otherFlag->getInt() != flag->getInt())
      return;
    if (other.getTpipeAttr().getPipe() != wait.getTpipeAttr().getPipe() ||
        other.getPipeAttr().getPipe() != wait.getPipeAttr().getPipe())
      return;
    shared = true;
  });
  return shared;
}


//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

class ProcessLoopInvariantReadPass
    : public PassWrapper<ProcessLoopInvariantReadPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProcessLoopInvariantReadPass)

  StringRef getArgument() const override {
    return "process-loop-invariant-read";
  }
  StringRef getDescription() const override {
    return "Sink loop-invariant Vector->Cube read waits into the consumer loop";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<hivm::HIVMDialect, scope::ScopeDialect, arith::ArithDialect,
                    scf::SCFDialect, bufferization::BufferizationDialect,
                    memref::MemRefDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override;

private:
  bool processCubeScope(scope::ScopeOp cubeScope, scf::ForOp loop);
};

bool ProcessLoopInvariantReadPass::processCubeScope(scope::ScopeOp cubeScope,
                                                    scf::ForOp loop) {
  IRRewriter rewriter(&getContext());

  // Collect the waits that are guaranteed to run before the main loop. Walking
  // the scope also reaches waits in nested regions, so keep only the ones in
  // this scope that dominate the loop: waits inside the loop itself or inside
  // a conditional polling wrapper do not dominate it and stay untouched.
  SmallVector<hivm::SyncBlockWaitOp> candidates;
  DominanceInfo dominance(cubeScope.getOperation());
  cubeScope.walk([&](hivm::SyncBlockWaitOp wait) {
    Operation *waitOp = wait.getOperation();
    if (waitOp->getParentOfType<scope::ScopeOp>() != cubeScope)
      return;
    if (loop->isAncestor(waitOp))
      return;
    if (!dominance.dominates(waitOp, loop.getOperation()))
      return;
    candidates.push_back(wait);
  });

  bool changed = false;
  for (hivm::SyncBlockWaitOp wait : candidates) {
    auto transferId = getTransferId(wait);
    if (!transferId) {
      LOG_DEBUG("wait has no transfer id: " << wait);
      continue;
    }
    if (isChannelSharedInScope(cubeScope, wait)) {
      LOG_DEBUG("channel of " << wait << " is waited on more than once");
      continue;
    }
    Value receive = findReceiveTensor(wait, *transferId);
    Operation *consumer = findConsumerInLoop(receive, loop);
    if (!consumer) {
      LOG_DEBUG("no in-loop consumer for " << wait);
      continue;
    }
    if (isInsideNestedLoop(consumer, loop.getOperation())) {
      LOG_DEBUG("consumer is inside a nested loop");
      continue;
    }
    Operation *blockRoot = getConsumerBlockRoot(consumer, loop);
    if (!blockRoot) {
      LOG_DEBUG("consumer has no block root");
      continue;
    }
    std::optional<int> consumerBlockId =
        CVPipeline::getOpBlockId(blockRoot);
    if (!consumerBlockId)
      consumerBlockId = CVPipeline::getOpBlockId(consumer);
    if (!consumerBlockId) {
      LOG_DEBUG("consumer has no ssbuffer block id");
      continue;
    }

    Location loc = wait.getLoc();
    Attribute blockId = rewriter.getI32IntegerAttr(*consumerBlockId);

    auto cloneWait = [&](OpBuilder &builder) {
      auto cloned = builder.create<hivm::SyncBlockWaitOp>(
          loc, wait.getTcoreTypeAttr(), wait.getTpipeAttr(), wait.getPipeAttr(),
          wait.getFlagId());
      cloned->setAttrs(wait->getAttrs());
      return cloned;
    };

    // 1) Zero-trip fallback: the producer published its token but the consumer
    //    loop never runs, so consume it here. Exactly one of the two waits
    //    executes. lowerBound/upperBound are loop invariant, so the condition
    //    stays valid after the for -> while rewrite.
    rewriter.setInsertionPoint(loop);
    Value loopIsEmpty =
        buildLoopNeverEntersCondition(rewriter, loop, blockId);
    auto emptyIf = rewriter.create<scf::IfOp>(loc, loopIsEmpty,
                                              /*withElseRegion=*/false);
    tagCubeSide(emptyIf, blockId);
    rewriter.setInsertionPointToStart(&emptyIf.getThenRegion().front());
    cloneWait(rewriter);

    // 2) First-execution guard in front of the block that contains the real
    //    consumer. The comparison is tagged with the block id, so CreateIfOps
    //    moves it into the consumer's ssbuffer.if together with the wait. It is
    //    inserted in front of the block root, not inside a nested user branch,
    //    so `blockCounter == blockCounterInit` really means the first execution
    //    of the block that owns the consumer.
    rewriter.setInsertionPoint(blockRoot);
    Value isFirst = buildFirstExecutionCondition(rewriter, loop, blockId);
    auto firstIf = rewriter.create<scf::IfOp>(loc, isFirst,
                                              /*withElseRegion=*/false);
    tagCubeSide(firstIf, blockId);
    rewriter.setInsertionPointToStart(&firstIf.getThenRegion().front());
    cloneWait(rewriter);

    rewriter.eraseOp(wait);
    changed = true;
    LOG_DEBUG("sank read wait before " << *consumer);
  }
  return changed;
}

void ProcessLoopInvariantReadPass::runOnOperation() {
  ModuleOp module = getOperation();
  if (CVPipeline::hasFallbackAttr(module))
    return;

  // Only the cube side is modelled: the candidate read waits are the
  // sync_block_wait ops at the head of the cube main loop's scope.
  SmallVector<scf::ForOp> cubeLoops;
  module.walk([&](scf::ForOp forOp) {
    if (!CVPipeline::isMainLoopOp(forOp.getOperation()))
      return;
    auto scopeOp = forOp->getParentOfType<scope::ScopeOp>();
    if (!scopeOp)
      return;
    auto core =
        scopeOp->getAttrOfType<hivm::TCoreTypeAttr>(hivm::TCoreTypeAttr::name);
    if (!core || core.getTcoretype() != hivm::TCoreType::CUBE)
      return;
    cubeLoops.push_back(forOp);
  });

  for (scf::ForOp cubeLoop : cubeLoops) {
    if (!canSinkIntoFor(cubeLoop)) {
      LOG_DEBUG("main loop is not a positive-step scf.for");
      continue;
    }

    scope::ScopeOp cubeScope = cubeLoop->getParentOfType<scope::ScopeOp>();
    if (!cubeScope)
      continue;

    (void)processCubeScope(cubeScope, cubeLoop);
  }
}

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createProcessLoopInvariantReadPass() {
  return std::make_unique<ProcessLoopInvariantReadPass>();
}
