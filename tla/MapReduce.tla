------------------------------ MODULE MapReduce ------------------------------
(*
 * Formal TLA+ specification of the MapReduce + ProcessGroup + Ordered
 * concurrency protocol in sharedmem/sharedmem.py.
 *
 * Actors modeled:
 *   - Main thread     (MapReduce.map receive/reduce/cleanup loop)
 *   - Feeder thread   (MapReduce.map feeder pushing work items + None sentinels)
 *   - Workers 0..W-1  (ProcessGroup._workerMain + MapReduce._main + Ordered)
 *   - Nannies 0..W-1  (ProcessGroup._workerNanny)
 *   - WorkerGuard     (ProcessGroup._workerGuard)
 *   - ErrorGuard      (ProcessGroup._errorGuard)
 *
 * Properties verified by TLC:
 *   1. Safety (TypeOK): Queue bounds, counter bounds, and state domains hold.
 *   2. Safety (NoSpuriousEmptyError): Main never calls get_exception() when no
 *      error was posted (rules out the N.append(j) race & queue.Empty crash).
 *   3. Safety (ResultIntegrity): Whenever MapReduce.map returns normally, it
 *      returns results for every item in 0..NumItems-1 with matching N[0].
 *   4. Safety (CleanAllDeadImpliesFeederDone): Clean worker shutdown implies
 *      feeder already recorded N[0] before sending None sentinels.
 *   5. Safety (OrderedSequence): When UseOrdered=TRUE, ordered blocks execute
 *      strictly in sequence order 0, 1, ..., k without skipping or reordering.
 *   6. Safety (SerializedNormalExit): In ProcessBackend without abort, worker
 *      rank w>0 only exits its finally block after rank w-1 has been joined.
 *   7. Safety (ErrorConsistency): Final outcome matches the fault (if any).
 *   8. Liveness (EventuallyTerminates): Under per-actor weak fairness, map()
 *      and all helper threads/processes always terminate without deadlock.
 *)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    NumWorkers,         \* Number of workers (ranks 0..NumWorkers-1)
    NumItems,           \* Number of work items (0..NumItems-1)
    QCap,               \* Capacity of work queue Q
    RCap,               \* Capacity of result queue R
    Backend,            \* "process" or "thread"
    UseOrdered,         \* TRUE if work() enters `with pool.ordered:`
    AllowWorkerExc,     \* TRUE to allow workers to raise an exception
    AllowWorkerKill,    \* TRUE to allow OS SIGKILL on process workers
    AllowReduceExc,     \* TRUE to allow reduce() to raise on main thread
    AllowFeederExc      \* TRUE to allow sequence iteration to raise in feeder

Workers == 0..(NumWorkers - 1)
Items == 0..(NumItems - 1)
Sentinel == -1

VARIABLES
    Q,                  \* Bounded work queue: Seq(Items \cup {Sentinel})
    R,                  \* Bounded result queue: Seq(Items)
    errors,             \* Queue(1) of error tags (non-empty once post_error runs)
    errorFlushed,       \* Models async mp.Queue flush: FALSE until flushed to pipe
    aborted,            \* ProcessGroup._aborted sticky Event (never cleared)
    allDead,            \* ProcessGroup._allDead Event
    semCount,           \* ProcessGroup.semaphore count
    exitTurn,           \* [Workers -> BOOLEAN] ProcessGroup._exit_turn events
    ordCounter,         \* Ordered.counter
    ordTrace,           \* Ghost: sequence of item indices that ran inside Ordered
    Nval,               \* -1 before N.append(j), else NumItems
    feederPc,           \* "feed", "setN", "sentinel", "done"
    feedIdx,            \* Next item index for feeder (0..NumItems)
    sentIdx,            \* Number of Sentinel items pushed (0..NumWorkers)
    wPc,                \* [Workers -> worker control state]
    wItem,              \* [Workers -> Items \cup {-1}]
    nannyPc,            \* [Workers -> {"wait", "done"}]
    wgCount,            \* Semaphore acquires completed by _workerGuard
    wgPc,               \* "wait", "done"
    egPc,               \* "watch", "killall", "done"
    mainPc,             \* Main thread control state
    received,           \* Subset of Items collected by main
    mainOutcome,        \* "none", "ok", "worker_exc", "reduce_exc", "bug_empty_errors"
    faultKind           \* Ghost: "none", "worker_exc", "worker_sigkill", "reduce_exc", "feeder_exc"

vars == <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
          ordCounter, ordTrace, Nval,
          feederPc, feedIdx, sentIdx,
          wPc, wItem, nannyPc, wgCount, wgPc, egPc,
          mainPc, received, mainOutcome, faultKind>>

WorkerDead(w) == wPc[w] \in {"dead_ok", "dead_sigkill", "dead_sigtrap"}
AllWorkersDead == \A w \in Workers : WorkerDead(w)

(*
 * Helper: ProcessGroup.abort() — sets sticky _aborted flag and releases all
 * _exit_turn events so no worker can block during teardown.
 *)
AbortGroup ==
    /\ aborted' = TRUE
    /\ exitTurn' = [w \in Workers |-> TRUE]

(*
 * Helper: ProcessGroup.post_error(e, tb) — enqueues the first error if Errors
 * is still empty, then triggers AbortGroup. In ProcessBackend, models async
 * Queue feeder-thread flush by setting errorFlushed' = FALSE initially.
 *)
PostError(tag) ==
    /\ IF Len(errors) = 0
       THEN /\ errors' = <<tag>>
            /\ errorFlushed' = (Backend = "thread")
       ELSE /\ UNCHANGED <<errors, errorFlushed>>
    /\ AbortGroup

Init ==
    /\ Q = <<>>
    /\ R = <<>>
    /\ errors = <<>>
    /\ errorFlushed = TRUE
    /\ aborted = FALSE
    /\ allDead = FALSE
    /\ semCount = 0
    /\ exitTurn = [w \in Workers |-> (w = 0)]
    /\ ordCounter = 0
    /\ ordTrace = <<>>
    /\ Nval = -1
    /\ feederPc = "feed"
    /\ feedIdx = 0
    /\ sentIdx = 0
    /\ wPc = [w \in Workers |-> "get"]
    /\ wItem = [w \in Workers |-> -1]
    /\ nannyPc = [w \in Workers |-> "wait"]
    /\ wgCount = 0
    /\ wgPc = "wait"
    /\ egPc = "watch"
    /\ mainPc = "recv"
    /\ received = {}
    /\ mainOutcome = "none"
    /\ faultKind = "none"

(* Models multiprocessing.Queue's background feeder flushing Errors to pipe *)
ErrorQueueFlush ==
    /\ Len(errors) > 0
    /\ ~errorFlushed
    /\ errorFlushed' = TRUE
    /\ UNCHANGED <<Q, R, errors, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx,
                   wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

(* ======================== Feeder Thread ======================== *)

FeederPutItem ==
    /\ feederPc = "feed"
    /\ feedIdx < NumItems
    /\ IF aborted \/ allDead
       THEN /\ feederPc' = "done"
            /\ feedIdx' = 0
            /\ UNCHANGED Q
       ELSE /\ Len(Q) < QCap
            /\ Q' = Append(Q, feedIdx)
            /\ feedIdx' = feedIdx + 1
            /\ UNCHANGED feederPc
    /\ UNCHANGED <<R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval, sentIdx,
                   wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

FeederFinishItems ==
    /\ feederPc = "feed"
    /\ feedIdx = NumItems
    /\ feederPc' = "setN"
    /\ feedIdx' = 0
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval, sentIdx,
                   wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

FeederRaise ==
    /\ AllowFeederExc
    /\ faultKind = "none"
    /\ feederPc = "feed"
    /\ feedIdx < NumItems
    /\ PostError("feeder_exc")
    /\ feederPc' = "done"
    /\ feedIdx' = 0
    /\ faultKind' = "feeder_exc"
    /\ UNCHANGED <<Q, R, allDead, semCount, ordCounter, ordTrace, Nval,
                   sentIdx, wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome>>

FeederSetN ==
    /\ feederPc = "setN"
    /\ Nval' = NumItems
    /\ feederPc' = "sentinel"
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, feedIdx, sentIdx,
                   wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

FeederPutSentinel ==
    /\ feederPc = "sentinel"
    /\ IF sentIdx = NumWorkers \/ aborted \/ allDead
       THEN /\ feederPc' = "done"
            /\ sentIdx' = 0
            /\ UNCHANGED Q
       ELSE /\ Len(Q) < QCap
            /\ Q' = Append(Q, Sentinel)
            /\ sentIdx' = sentIdx + 1
            /\ UNCHANGED feederPc
    /\ UNCHANGED <<R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval, feedIdx,
                   wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

(* ==================== Workers (Process or Thread) ==================== *)

WorkerGet(w) ==
    /\ wPc[w] = "get"
    /\ IF aborted
       THEN /\ wPc' = [wPc EXCEPT ![w] = "finally"]
            /\ UNCHANGED <<Q, wItem>>
       ELSE IF Len(Q) > 0
            THEN /\ Q' = Tail(Q)
                 /\ IF Head(Q) = Sentinel
                    THEN /\ wPc' = [wPc EXCEPT ![w] = "finally"]
                         /\ UNCHANGED wItem
                    ELSE /\ wPc' = [wPc EXCEPT ![w] = "work"]
                         /\ wItem' = [wItem EXCEPT ![w] = Head(Q)]
            ELSE /\ allDead
                 /\ wPc' = [wPc EXCEPT ![w] = "finally"]
                 /\ UNCHANGED <<Q, wItem>>
    /\ UNCHANGED <<R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

WorkerWorkOk(w) ==
    /\ wPc[w] = "work"
    /\ wPc' = [wPc EXCEPT ![w] = IF UseOrdered THEN "ord_wait" ELSE "put"]
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

WorkerRaise(w) ==
    /\ AllowWorkerExc
    /\ faultKind = "none"
    /\ wPc[w] = "work"
    /\ wPc' = [wPc EXCEPT ![w] = "post_err"]
    /\ wItem' = [wItem EXCEPT ![w] = -1]
    /\ faultKind' = "worker_exc"
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome>>

WorkerOrdEnter(w) ==
    /\ wPc[w] = "ord_wait"
    /\ IF aborted
       THEN /\ wPc' = [wPc EXCEPT ![w] = "finally"]
            /\ wItem' = [wItem EXCEPT ![w] = -1]
       ELSE /\ ordCounter = wItem[w]
            /\ wPc' = [wPc EXCEPT ![w] = "ord_body"]
            /\ UNCHANGED wItem
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

WorkerOrdExit(w) ==
    /\ wPc[w] = "ord_body"
    /\ ordTrace' = Append(ordTrace, wItem[w])
    /\ ordCounter' = ordCounter + 1
    /\ wPc' = [wPc EXCEPT ![w] = "put"]
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   Nval, feederPc, feedIdx, sentIdx, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

WorkerPutResult(w) ==
    /\ wPc[w] = "put"
    /\ IF aborted
       THEN /\ wPc' = [wPc EXCEPT ![w] = "finally"]
            /\ wItem' = [wItem EXCEPT ![w] = -1]
            /\ UNCHANGED R
       ELSE IF Len(R) < RCap
            THEN /\ R' = Append(R, wItem[w])
                 /\ wPc' = [wPc EXCEPT ![w] = "get"]
                 /\ wItem' = [wItem EXCEPT ![w] = -1]
            ELSE /\ allDead
                 /\ wPc' = [wPc EXCEPT ![w] = "finally"]
                 /\ wItem' = [wItem EXCEPT ![w] = -1]
                 /\ UNCHANGED R
    /\ UNCHANGED <<Q, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

WorkerPostError(w) ==
    /\ wPc[w] = "post_err"
    /\ PostError("worker_exc")
    /\ wPc' = [wPc EXCEPT ![w] = "finally"]
    /\ UNCHANGED <<Q, R, allDead, semCount, ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

WorkerFinallyExit(w) ==
    /\ wPc[w] = "finally"
    /\ (Backend = "thread" \/ aborted \/ exitTurn[w])
    /\ wPc' = [wPc EXCEPT ![w] = "dead_ok"]
    /\ wItem' = [wItem EXCEPT ![w] = -1]
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

WorkerSigKill(w) ==
    /\ Backend = "process"
    /\ AllowWorkerKill
    /\ faultKind = "none"
    /\ ~WorkerDead(w)
    /\ wPc' = [wPc EXCEPT ![w] = "dead_sigkill"]
    /\ wItem' = [wItem EXCEPT ![w] = -1]
    /\ faultKind' = "worker_sigkill"
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, nannyPc, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome>>

(* ==================== Nannies, WorkerGuard, ErrorGuard ==================== *)

NannyJoin(w) ==
    /\ nannyPc[w] = "wait"
    /\ WorkerDead(w)
    /\ IF wPc[w] = "dead_sigkill"
       THEN PostError("worker_sigkill")
       ELSE /\ UNCHANGED <<errors, errorFlushed, aborted>>
            /\ exitTurn' = IF w + 1 < NumWorkers
                           THEN [exitTurn EXCEPT ![w + 1] = TRUE]
                           ELSE exitTurn
    /\ semCount' = semCount + 1
    /\ nannyPc' = [nannyPc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<Q, R, allDead, ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, wgCount, wgPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

WorkerGuardStep ==
    /\ wgPc = "wait"
    /\ IF wgCount < NumWorkers
       THEN /\ semCount > 0
            /\ semCount' = semCount - 1
            /\ wgCount' = wgCount + 1
            /\ UNCHANGED <<allDead, wgPc>>
       ELSE /\ allDead' = TRUE
            /\ wgPc' = "done"
            /\ UNCHANGED <<semCount, wgCount>>
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, egPc,
                   mainPc, received, mainOutcome, faultKind>>

ErrorGuardWatch ==
    /\ egPc = "watch"
    /\ IF allDead
       THEN egPc' = "done"
       ELSE /\ aborted
            /\ egPc' = "killall"
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, wgCount, wgPc,
                   mainPc, received, mainOutcome, faultKind>>

ErrorGuardKillAll ==
    /\ egPc = "killall"
    /\ AbortGroup
    /\ IF Backend = "process"
       THEN /\ wPc' = [w \in Workers |-> IF WorkerDead(w) THEN wPc[w] ELSE "dead_sigtrap"]
            /\ wItem' = [w \in Workers |-> -1]
            /\ egPc' = "done"
       ELSE /\ AllWorkersDead
            /\ egPc' = "done"
            /\ UNCHANGED <<wPc, wItem>>
    /\ UNCHANGED <<Q, R, errors, errorFlushed, allDead, semCount,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, nannyPc, wgCount, wgPc,
                   mainPc, received, mainOutcome, faultKind>>

(* ======================== Main Thread ======================== *)

MainRecv ==
    /\ mainPc = "recv"
    /\ IF aborted
       THEN /\ mainPc' = "get_exc"
            /\ UNCHANGED <<R, received>>
       ELSE IF Len(R) > 0
            THEN /\ received' = received \cup {Head(R)}
                 /\ R' = Tail(R)
                 /\ mainPc' = "reduce"
            ELSE /\ allDead
                 \* Clean shutdown: all workers exited without abort & R is empty
                 /\ mainPc' = "join_ok"
                 /\ UNCHANGED <<R, received>>
    /\ UNCHANGED <<Q, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   mainOutcome, faultKind>>

MainReduceOk ==
    /\ mainPc = "reduce"
    /\ mainPc' = IF Nval /= -1 /\ Cardinality(received) = Nval THEN "join_ok" ELSE "recv"
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   received, mainOutcome, faultKind>>

MainReduceRaise ==
    /\ AllowReduceExc
    /\ faultKind = "none"
    /\ mainPc = "reduce"
    /\ mainOutcome' = "reduce_exc"
    /\ mainPc' = "cleanup_abort"
    /\ faultKind' = "reduce_exc"
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   received>>

MainGetException ==
    /\ mainPc = "get_exc"
    /\ IF Len(errors) > 0
       THEN /\ errorFlushed    \* Models Errors.get(timeout=...) waiting for pipe flush
            /\ errors' = Tail(errors)
            /\ mainOutcome' = "worker_exc"
       ELSE /\ mainOutcome' = "bug_empty_errors"
            /\ UNCHANGED errors
    /\ mainPc' = "cleanup_abort"
    /\ UNCHANGED <<Q, R, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   received, faultKind>>

MainJoinOk ==
    /\ mainPc = "join_ok"
    /\ allDead
    /\ \A w \in Workers : nannyPc[w] = "done"
    /\ egPc = "done"
    /\ wgPc = "done"
    /\ feederPc = "done"
    /\ IF aborted
       THEN /\ IF Len(errors) > 0
               THEN /\ errorFlushed
                    /\ errors' = Tail(errors)
                    /\ mainOutcome' = "worker_exc"
               ELSE /\ mainOutcome' = "bug_empty_errors"
                    /\ UNCHANGED errors
       ELSE /\ mainOutcome' = "ok"
            /\ UNCHANGED errors
    /\ mainPc' = "done"
    /\ UNCHANGED <<Q, R, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   received, faultKind>>

MainCleanupAbort ==
    /\ mainPc = "cleanup_abort"
    /\ AbortGroup
    /\ mainPc' = "cleanup_kill"
    /\ UNCHANGED <<Q, R, errors, errorFlushed, allDead, semCount,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   received, mainOutcome, faultKind>>

MainCleanupKill ==
    /\ mainPc = "cleanup_kill"
    /\ IF Backend = "process"
       THEN /\ wPc' = [w \in Workers |-> IF WorkerDead(w) THEN wPc[w] ELSE "dead_sigtrap"]
            /\ wItem' = [w \in Workers |-> -1]
            /\ mainPc' = "cleanup_join"
       ELSE /\ AllWorkersDead
            /\ mainPc' = "cleanup_join"
            /\ UNCHANGED <<wPc, wItem>>
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, nannyPc, wgCount, wgPc, egPc,
                   received, mainOutcome, faultKind>>

MainCleanupJoin ==
    /\ mainPc = "cleanup_join"
    /\ allDead
    /\ \A w \in Workers : nannyPc[w] = "done"
    /\ egPc = "done"
    /\ wgPc = "done"
    /\ feederPc = "done"
    /\ mainPc' = "done"
    /\ UNCHANGED <<Q, R, errors, errorFlushed, aborted, allDead, semCount, exitTurn,
                   ordCounter, ordTrace, Nval,
                   feederPc, feedIdx, sentIdx, wPc, wItem, nannyPc, wgCount, wgPc, egPc,
                   received, mainOutcome, faultKind>>

Terminated ==
    /\ mainPc = "done"
    /\ AllWorkersDead
    /\ \A w \in Workers : nannyPc[w] = "done"
    /\ egPc = "done"
    /\ wgPc = "done"
    /\ feederPc = "done"

DoneStutter ==
    /\ Terminated
    /\ UNCHANGED vars

(* Per-actor progress steps (used for compact, equivalent weak fairness) *)
FeederProgress ==
    FeederPutItem \/ FeederFinishItems \/ FeederSetN \/ FeederPutSentinel

WorkerProgress(w) ==
    \/ WorkerGet(w)
    \/ WorkerWorkOk(w)
    \/ WorkerOrdEnter(w)
    \/ WorkerOrdExit(w)
    \/ WorkerPutResult(w)
    \/ WorkerPostError(w)
    \/ WorkerFinallyExit(w)

ErrorGuardProgress == ErrorGuardWatch \/ ErrorGuardKillAll

MainProgress ==
    \/ MainRecv
    \/ MainReduceOk
    \/ MainGetException
    \/ MainJoinOk
    \/ MainCleanupAbort
    \/ MainCleanupKill
    \/ MainCleanupJoin

Next ==
    \/ ErrorQueueFlush
    \/ FeederPutItem
    \/ FeederFinishItems
    \/ FeederRaise
    \/ FeederSetN
    \/ FeederPutSentinel
    \/ \E w \in Workers :
        \/ WorkerGet(w)
        \/ WorkerWorkOk(w)
        \/ WorkerRaise(w)
        \/ WorkerOrdEnter(w)
        \/ WorkerOrdExit(w)
        \/ WorkerPutResult(w)
        \/ WorkerPostError(w)
        \/ WorkerFinallyExit(w)
        \/ WorkerSigKill(w)
        \/ NannyJoin(w)
    \/ WorkerGuardStep
    \/ ErrorGuardWatch
    \/ ErrorGuardKillAll
    \/ MainRecv
    \/ MainReduceOk
    \/ MainReduceRaise
    \/ MainGetException
    \/ MainJoinOk
    \/ MainCleanupAbort
    \/ MainCleanupKill
    \/ MainCleanupJoin
    \/ DoneStutter

Fairness ==
    /\ WF_vars(ErrorQueueFlush)
    /\ WF_vars(FeederProgress)
    /\ \A w \in Workers : WF_vars(WorkerProgress(w))
    /\ \A w \in Workers : WF_vars(NannyJoin(w))
    /\ WF_vars(WorkerGuardStep)
    /\ WF_vars(ErrorGuardProgress)
    /\ WF_vars(MainProgress)

Spec == Init /\ [][Next]_vars /\ Fairness

(* ======================== Invariants & Properties ======================== *)

TypeOK ==
    /\ Len(Q) <= QCap
    /\ Len(R) <= RCap
    /\ Len(errors) <= 1
    /\ errorFlushed \in BOOLEAN
    /\ aborted \in BOOLEAN
    /\ allDead \in BOOLEAN
    /\ semCount \in 0..NumWorkers
    /\ ordCounter \in 0..NumItems
    /\ Nval \in {-1, NumItems}
    /\ received \subseteq Items

(* Main never fails with queue.Empty from get_exception() *)
NoSpuriousEmptyError ==
    mainOutcome /= "bug_empty_errors"

(* Normal completion always produces all results and matching N[0] *)
ResultIntegrity ==
    (mainPc = "done" /\ mainOutcome = "ok") =>
        (received = Items /\ Nval = NumItems)

(* Clean worker shutdown implies feeder finished setting N *)
CleanAllDeadImpliesFeederDone ==
    (allDead /\ ~aborted) => (Nval = NumItems)

(* Ordered blocks execute strictly in 0, 1, 2, ... order *)
OrderedSequence ==
    /\ \A i \in 1..Len(ordTrace) : ordTrace[i] = i - 1
    /\ (UseOrdered /\ mainPc = "done" /\ mainOutcome = "ok") =>
        (Len(ordTrace) = NumItems)

(* In ProcessBackend without abort, worker rank w>0 only exits after rank w-1 is joined *)
SerializedNormalExit ==
    (Backend = "process" /\ ~aborted) =>
        \A w \in Workers :
            (w > 0 /\ wPc[w] = "dead_ok") => (nannyPc[w - 1] = "done")

(* Exception outcome matches whether a fault occurred *)
ErrorConsistency ==
    (mainPc = "done") =>
        /\ (mainOutcome = "ok" => faultKind = "none")
        /\ (mainOutcome = "reduce_exc" => faultKind = "reduce_exc")
        /\ (mainOutcome = "worker_exc" => faultKind \in {"worker_exc", "worker_sigkill", "feeder_exc"})

(* Liveness: MapReduce.map and all helper threads/processes always terminate *)
EventuallyTerminates == <>Terminated
===============================================================================
