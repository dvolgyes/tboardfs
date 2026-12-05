---- MODULE LiveRefresh ----
\* Model of State::touch in rust/src/mount/live.rs: FUSE workers refresh
\* source directories while the event files change on disk.
\*
\* Each critical section of the State mutex is one atomic step. No other lock
\* is taken inside one, so this reduction keeps every interleaving that matters.
\* The owner lock is the update_lock Arc of a Local, identified by its
\* generation: a re-added directory gets a new Local and a new lock.
\* Shards are a version number; arc identifies the Arc that holds them, so a
\* change and a change back are two different Arcs, as with Arc::ptr_eq.

EXTENDS Integers

CONSTANTS Threads, MaxData, MaxEnv

Paths == {"R", "P", "C"}
Parent == [x \in Paths |-> IF x = "C" THEN "P" ELSE "R"]
Kids(x) == {y \in Paths \ {"R"} : Parent[y] = x}
Below(x) == {y \in Paths : y = x \/ (y # "R" /\ (Parent[y] = x \/ Parent[Parent[y]] = x))}
NoIdx == -1
Data == 0..MaxData
Holding == {"work", "refresh", "pub"}
Results == [k : {"err", "none"}] \cup [k : {"dir"}, v : Data]

VARIABLES disk, t, envLeft, pc, tx, tg, ta, td, ti, tr

vars == <<disk, t, envLeft, pc, tx, tg, ta, td, ti, tr>>
local == <<tx, tg, ta, td, ti, tr>>

Seen(x) == IF disk.ex[x] THEN disk.data[x] ELSE 0

SetData(T, x, d) ==
    IF T.data[x] = d THEN T
    ELSE [T EXCEPT !.data[x] = d, !.arc[x] = T.next, !.dirty[x] = TRUE, !.next = @ + 1]

\* State::add: a run gets its event files and is dirty; a folder that only
\* leads to a run starts empty and clean.
Add(T, y, run) ==
    [T EXCEPT !.live[y] = TRUE, !.gen[y] = T.next, !.arc[y] = T.next + 1,
              !.data[y] = IF run THEN Seen(y) ELSE 0, !.dirty[y] = run,
              !.pub[y] = 0, !.idx[y] = NoIdx, !.next = @ + 2]

Gone(T, Z) ==
    [T EXCEPT !.live = [z \in Paths |-> z \notin Z /\ T.live[z]],
              !.gen = [z \in Paths |-> IF z \in Z THEN 0 ELSE T.gen[z]],
              !.arc = [z \in Paths |-> IF z \in Z THEN 0 ELSE T.arc[z]],
              !.data = [z \in Paths |-> IF z \in Z THEN 0 ELSE T.data[z]],
              !.dirty = [z \in Paths |-> z \notin Z /\ T.dirty[z]],
              !.pub = [z \in Paths |-> IF z \in Z THEN 0 ELSE T.pub[z]],
              !.idx = [z \in Paths |-> IF z \in Z THEN NoIdx ELSE T.idx[z]]]

Remove(T, y) == Gone(T, Below(y))

\* Root::discover returns only folders with event files.
Run(y) == Seen(y) # 0

Discover(T, y) ==
    LET T1 == IF Run(y) \/ (y = "P" /\ Run("C")) THEN Add(T, y, Run(y)) ELSE T
    IN IF y = "P" /\ Run("C") THEN Add(T1, "C", TRUE) ELSE T1

\* State::scan: drop vanished child directories, discover new ones, then
\* re-read the event files of x itself.
ScanKid(T, x, y) ==
    LET listed == disk.ex[x] /\ disk.ex[y]
    IN IF T.live[y] /\ ~listed THEN Remove(T, y)
       ELSE IF ~T.live[y] /\ listed THEN Discover(T, y)
       ELSE T

Scan(T, x) ==
    LET T1 == IF x = "C" THEN T ELSE ScanKid(T, x, IF x = "R" THEN "P" ELSE "C")
    IN SetData(T1, x, Seen(x))

Restat(T, x) == SetData(T, x, Seen(x))

RECURSIVE Prune(_, _)
Prune(T, x) ==
    IF x = "R" \/ T.data[x] # 0 \/ T.pub[x] # 0 \/ \E y \in Kids(x) : T.live[y]
    THEN T
    ELSE Prune(Remove(T, x), Parent[x])

Valid(T, th) == T.live[tx[th]] /\ T.gen[tx[th]] = tg[th]

Init ==
    /\ disk \in [ex : {[x \in Paths |-> TRUE]}, data : [Paths -> Data]]
    /\ t = Discover([live |-> [x \in Paths |-> x = "R"],
                     gen |-> [x \in Paths |-> 0],
                     arc |-> [x \in Paths |-> IF x = "R" THEN 1 ELSE 0],
                     data |-> [x \in Paths |-> IF x = "R" THEN disk.data[x] ELSE 0],
                     dirty |-> [x \in Paths |-> x = "R" /\ Run(x)],
                     pub |-> [x \in Paths |-> 0],
                     idx |-> [x \in Paths |-> NoIdx],
                     next |-> 2], "P")
    /\ envLeft = MaxEnv
    /\ pc = [th \in Threads |-> "idle"]
    /\ tx = [th \in Threads |-> "R"]
    /\ tg = [th \in Threads |-> 0]
    /\ ta = [th \in Threads |-> 0]
    /\ td = [th \in Threads |-> 0]
    /\ ti = [th \in Threads |-> NoIdx]
    /\ tr = [th \in Threads |-> [k |-> "none"]]

Finish(th) ==
    /\ pc' = [pc EXCEPT ![th] = "idle"]
    /\ tx' = [tx EXCEPT ![th] = "R"]
    /\ tg' = [tg EXCEPT ![th] = 0]
    /\ ta' = [ta EXCEPT ![th] = 0]
    /\ td' = [td EXCEPT ![th] = 0]
    /\ ti' = [ti EXCEPT ![th] = NoIdx]
    /\ tr' = [tr EXCEPT ![th] = [k |-> "none"]]

\* The kernel asks about a visible inode owned by x.
Begin(th) ==
    /\ pc[th] = "idle"
    /\ \E x \in Paths :
        /\ t.live[x]
        /\ tx' = [tx EXCEPT ![th] = x]
        /\ tg' = [tg EXCEPT ![th] = t.gen[x]]
    /\ pc' = [pc EXCEPT ![th] = "top"]
    /\ UNCHANGED <<disk, t, envLeft, ta, td, ti, tr>>

\* Loop head: the inode must still be visible, else ENOENT.
Top(th) ==
    /\ pc[th] = "top"
    /\ IF Valid(t, th)
       THEN pc' = [pc EXCEPT ![th] = "own"] /\ UNCHANGED local
       ELSE Finish(th)
    /\ UNCHANGED <<disk, t, envLeft>>

Own(th) ==
    /\ pc[th] = "own"
    /\ ~\E o \in Threads \ {th} : pc[o] \in Holding /\ tg[o] = tg[th]
    /\ pc' = [pc EXCEPT ![th] = "work"]
    /\ UNCHANGED <<disk, t, envLeft, local>>

\* The first critical section under the owner lock: an optional scan of the
\* parent, a scan or restat of x, then either nothing to do or a snapshot.
Work(th) ==
    /\ pc[th] = "work"
    /\ LET x == tx[th] IN
       IF ~Valid(t, th) THEN Finish(th) /\ UNCHANGED t
       ELSE \E sp, scanned, checked, side \in BOOLEAN :
         LET T1 == IF sp /\ x # "R" THEN Scan(t, Parent[x]) ELSE t
             T2 == IF scanned THEN Scan(T1, x)
                   ELSE IF checked THEN Restat(T1, x) ELSE T1
             skip == /\ ~T2.dirty[x]
                     /\ \/ T2.data[x] = 0
                        \/ ~(scanned \/ (checked /\ side /\ T2.idx[x] # NoIdx))
         IN IF ~Valid(T1, th) THEN t' = T1 /\ Finish(th)
            ELSE IF skip THEN t' = Prune(T2, x) /\ Finish(th)
            ELSE /\ t' = [T2 EXCEPT !.idx[x] = NoIdx]
                 /\ ta' = [ta EXCEPT ![th] = T2.arc[x]]
                 /\ td' = [td EXCEPT ![th] = T2.data[x]]
                 /\ ti' = [ti EXCEPT ![th] = IF T2.data[x] = 0 THEN NoIdx ELSE T2.idx[x]]
                 /\ pc' = [pc EXCEPT ![th] = "refresh"]
                 /\ UNCHANGED <<tx, tg, tr>>
    /\ UNCHANGED <<disk, envLeft>>

\* LiveIndex::refresh_cached without any lock. It reports no change only when
\* the index was built from the same shards; it can always fail with EIO.
Outcomes(th) ==
    IF td[th] = 0 THEN {[k |-> "dir", v |-> 0]}
    ELSE {[k |-> "err"], [k |-> "dir", v |-> td[th]]}
         \cup (IF ti[th] = td[th] THEN {[k |-> "none"]} ELSE {})

Refresh(th) ==
    /\ pc[th] = "refresh"
    /\ \E r \in Outcomes(th) : tr' = [tr EXCEPT ![th] = r]
    /\ pc' = [pc EXCEPT ![th] = "pub"]
    /\ UNCHANGED <<disk, t, envLeft, tx, tg, ta, td, ti>>

\* The second critical section: retry when the owner or its shards changed,
\* else store the index and publish.
Pub(th) ==
    /\ pc[th] = "pub"
    /\ LET x == tx[th] IN
       IF ~Valid(t, th) \/ t.arc[x] # ta[th]
       THEN /\ pc' = [pc EXCEPT ![th] = "top"]
            /\ UNCHANGED <<t, local>>
       ELSE /\ t' = CASE tr[th].k = "err" -> [t EXCEPT !.idx[x] = ti[th]]
                      [] tr[th].k = "none" ->
                           Prune([t EXCEPT !.idx[x] = ti[th], !.dirty[x] = FALSE], x)
                      [] OTHER ->
                           Prune([t EXCEPT !.idx[x] = IF td[th] = 0 THEN NoIdx ELSE tr[th].v,
                                           !.dirty[x] = FALSE,
                                           !.pub[x] = tr[th].v], x)
            /\ Finish(th)
    /\ UNCHANGED <<disk, envLeft>>

Env ==
    /\ envLeft > 0
    /\ envLeft' = envLeft - 1
    /\ \/ \E x \in Paths, d \in Data :
            /\ d # disk.data[x]
            /\ disk' = [disk EXCEPT !.data[x] = d]
       \/ \E x \in Paths \ {"R"} :
            /\ disk.ex[x]
            /\ disk' = [disk EXCEPT !.ex = [z \in Paths |-> z \notin Below(x) /\ disk.ex[z]]]
       \/ \E x \in Paths \ {"R"} :
            /\ ~disk.ex[x]
            /\ disk.ex[Parent[x]]
            /\ disk' = [disk EXCEPT !.ex[x] = TRUE]
    /\ UNCHANGED <<t, pc, local>>

Next ==
    \/ Env
    \/ \E th \in Threads :
        Begin(th) \/ Top(th) \/ Own(th) \/ Work(th) \/ Refresh(th) \/ Pub(th)

Spec ==
    /\ Init /\ [][Next]_vars
    /\ \A th \in Threads :
        /\ WF_vars(Top(th)) /\ SF_vars(Own(th)) /\ WF_vars(Work(th))
        /\ WF_vars(Refresh(th)) /\ WF_vars(Pub(th))

TypeOK ==
    /\ envLeft \in 0..MaxEnv
    /\ pc \in [Threads -> {"idle", "top", "own"} \cup Holding]
    /\ t.idx \in [Paths -> Data \cup {NoIdx}]
    /\ t.pub \in [Paths -> Data]
    /\ t.data \in [Paths -> Data]
    /\ tr \in [Threads -> Results]

\* The tree keeps every live directory under a live parent.
TreeShape == t.live["R"] /\ \A y \in Paths : t.live[y] => t.live[Parent[y]]

\* At most one worker refreshes one generation of a directory.
OwnerExclusive ==
    \A a, b \in Threads :
        a # b /\ pc[a] \in Holding /\ pc[b] \in Holding => tg[a] # tg[b]

\* A taken index is not also in the tree.
IndexTakenOnce ==
    \A th \in Threads :
        pc[th] \in {"refresh", "pub"} /\ Valid(t, th) => t.idx[tx[th]] = NoIdx

\* A stored index describes exactly what is published, so "no change" from
\* refresh_cached is correct.
IndexIsPublished ==
    \A x \in Paths : t.live[x] /\ t.idx[x] # NoIdx => t.idx[x] = t.pub[x]

\* A clean directory publishes its current shards: no stale publish.
CleanIsFresh ==
    \A x \in Paths : t.live[x] /\ ~t.dirty[x] => t.pub[x] = t.data[x]

\* Every touch returns, also with concurrent scans and retries.
Terminates == \A th \in Threads : pc[th] # "idle" ~> pc[th] = "idle"
====
