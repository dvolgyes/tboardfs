---- MODULE Activity ----
\* Model of Activity in rust/src/mount/live.rs: FUSE requests count as
\* foreground work, and prefetch workers wait in Indexer::checkpoint while
\* foreground work runs, until the mount stops. A Condvar wait releases the
\* mutex atomically and can wake without a notify.

EXTENDS Naturals, FiniteSets

CONSTANTS Fg, Workers, Jobs

VARIABLES fg, stopped, waiting, fpc, wpc, left, mpc

vars == <<fg, stopped, waiting, fpc, wpc, left, mpc>>

Init ==
    /\ fg = 0
    /\ stopped = FALSE
    /\ waiting = {}
    /\ fpc = [f \in Fg |-> "idle"]
    /\ wpc = [w \in Workers |-> "check"]
    /\ left = [w \in Workers |-> Jobs]
    /\ mpc = "serve"

\* Indexer::activity
Enter(f) ==
    /\ mpc = "serve"
    /\ fpc[f] = "idle"
    /\ fg' = fg + 1
    /\ fpc' = [fpc EXCEPT ![f] = "busy"]
    /\ UNCHANGED <<stopped, waiting, wpc, left, mpc>>

\* Drop for Foreground
Leave(f) ==
    /\ fpc[f] = "busy"
    /\ fg' = fg - 1
    /\ fpc' = [fpc EXCEPT ![f] = "idle"]
    /\ waiting' = IF fg - 1 = 0 THEN {} ELSE waiting
    /\ UNCHANGED <<stopped, wpc, left, mpc>>

\* Indexer::checkpoint: wait_while(foreground != 0 && !stopped)
Check(w) ==
    /\ wpc[w] = "check"
    /\ IF fg # 0 /\ ~stopped
       THEN waiting' = waiting \cup {w} /\ wpc' = [wpc EXCEPT ![w] = "wait"]
       ELSE UNCHANGED waiting
            /\ wpc' = [wpc EXCEPT ![w] = IF stopped THEN "done" ELSE "work"]
    /\ UNCHANGED <<fg, stopped, fpc, left, mpc>>

Wake(w) ==
    /\ wpc[w] = "wait"
    /\ w \notin waiting
    /\ wpc' = [wpc EXCEPT ![w] = "check"]
    /\ UNCHANGED <<fg, stopped, waiting, fpc, left, mpc>>

Spurious(w) ==
    /\ wpc[w] = "wait"
    /\ w \in waiting
    /\ waiting' = waiting \ {w}
    /\ wpc' = [wpc EXCEPT ![w] = "check"]
    /\ UNCHANGED <<fg, stopped, fpc, left, mpc>>

\* warm_shard between two checkpoints
Work(w) ==
    /\ wpc[w] = "work"
    /\ left' = [left EXCEPT ![w] = @ - 1]
    /\ wpc' = [wpc EXCEPT ![w] = IF left[w] = 1 THEN "done" ELSE "check"]
    /\ UNCHANGED <<fg, stopped, waiting, fpc, mpc>>

\* The FUSE session ends, then mount calls Indexer::stop and joins prefetch.
EndSession ==
    /\ mpc = "serve"
    /\ mpc' = "stop"
    /\ UNCHANGED <<fg, stopped, waiting, fpc, wpc, left>>

Stop ==
    /\ mpc = "stop"
    /\ stopped' = TRUE
    /\ mpc' = "notify"
    /\ UNCHANGED <<fg, waiting, fpc, wpc, left>>

Notify ==
    /\ mpc = "notify"
    /\ waiting' = {}
    /\ mpc' = "join"
    /\ UNCHANGED <<fg, stopped, fpc, wpc, left>>

Join ==
    /\ mpc = "join"
    /\ \A w \in Workers : wpc[w] = "done"
    /\ mpc' = "done"
    /\ UNCHANGED <<fg, stopped, waiting, fpc, wpc, left>>

Next ==
    \/ EndSession \/ Stop \/ Notify \/ Join
    \/ \E f \in Fg : Enter(f) \/ Leave(f)
    \/ \E w \in Workers : Check(w) \/ Wake(w) \/ Spurious(w) \/ Work(w)

Spec ==
    /\ Init /\ [][Next]_vars
    /\ WF_vars(Stop) /\ WF_vars(Notify) /\ WF_vars(Join)
    /\ \A f \in Fg : WF_vars(Leave(f))
    /\ \A w \in Workers : WF_vars(Check(w)) /\ WF_vars(Wake(w)) /\ WF_vars(Work(w))

TypeOK ==
    /\ fg \in 0..Cardinality(Fg)
    /\ waiting \subseteq Workers
    /\ wpc \in [Workers -> {"check", "wait", "work", "done"}]
    /\ \A w \in waiting : wpc[w] = "wait"

\* The foreground count matches the requests in flight.
Counted == fg = Cardinality({f \in Fg : fpc[f] = "busy"})

\* After stop, the prefetch thread ends and the join returns.
StopEnds == mpc = "stop" ~> mpc = "done"

\* When foreground work ends for good, the prefetch finishes: no lost wakeup.
IdleProgress == <>[](fg = 0) => <>(\A w \in Workers : wpc[w] = "done")
====
