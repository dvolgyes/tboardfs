----------------------------- MODULE TraceFuse ------------------------------
(***************************************************************************)
(* Trace validation of rust/src/mount/tree/conformance.rs against          *)
(* FuseKernel: every logged kernel event must be one step of its action,   *)
(* every refresh event a sequence of Refresh steps, and the tree after     *)
(* each event must equal the logged tree.  TraceData is written by the     *)
(* test with TBOARDFS_TRACE set.  Unfinished is violated exactly when TLC  *)
(* replays the whole trace, so a violation means the trace is accepted.    *)
(*                                                                         *)
(* Refresh steps are searched in one order: removals before births, and    *)
(* births by increasing generation, which is the order of Tree::push.     *)
(* A listing is republished only when an open handle shares it, because   *)
(* otherwise a new listing identity is not observable.                     *)
(***************************************************************************)
EXTENDS FuseKernel, Sequences, TraceData

VARIABLES i, ph, rep

Ev == Trace[i]

Kept(T, s) ==
    IF T.node[s].list = NoList THEN {} ELSE T.node[s].list.kids

Proj(T) ==
    [node |-> [s \in Slots |->
                 IF ~Live(T, s) THEN Empty
                 ELSE [parent |-> T.node[s].parent, gen |-> T.node[s].gen,
                       link |-> T.node[s].link, dir |-> T.node[s].dir,
                       lookups |-> T.node[s].lookups, holds |-> T.node[s].holds,
                       children |-> T.node[s].children, kids |-> Kept(T, s)]],
     dirs |-> {[h |-> h, ino |-> T.dirs[h].ino, gen |-> T.dirs[h].gen,
                kids |-> IF T.dirs[h].list = NoList THEN {} ELSE T.dirs[h].list.kids,
                owned |-> T.dirs[h].list # NoList /\ Owned(T, T.dirs[h].list)]
               : h \in Open(T)},
     share |-> {p \in Open(T) \X Open(T) :
                  p[1] < p[2] /\ T.dirs[p[1]].list # NoList
                  /\ T.dirs[p[1]].list = T.dirs[p[2]].list}]

Obs(E) ==
    [node |-> [s \in Slots |-> IF s <= Len(E.post.node) THEN E.post.node[s] ELSE Empty],
     dirs |-> E.post.dirs,
     share |-> E.post.share]

Born(P, s) == P.node[s].gen # 0 /\ ~(Live(t, s) /\ t.node[s].gen = P.node[s].gen)
Drop(P, p, e) == Live(t, p) /\ P.node[p].gen = t.node[p].gen /\ e \notin P.node[p].kids

TRemove(P) ==
    \E p \in Slots : \E e \in Kids(p) : Drop(P, p, e) /\ RemoveChild(p, e)

TBirth(P) ==
    /\ ~\E p \in Slots : \E e \in Kids(p) : Drop(P, p, e)
    /\ \E s \in Slots :
        /\ Born(P, s)
        /\ \A r \in Slots : Born(P, r) => P.node[s].gen <= P.node[r].gen
        /\ Birth(P.node[s].parent, s, P.node[s].dir, P.node[s].gen)

TRepublish ==
    \E p \in Slots \ rep :
        /\ Live(t, p)
        /\ t.node[p].list # NoList
        /\ Shares(t, t.node[p].list) > 0
        /\ Republish(p)
        /\ rep' = rep \cup {p}

KStep(E) ==
    CASE E.op = "lookup" -> KLookup(E.a, E.b)
      [] E.op = "readdirplus" -> KReaddirplus(E.a, <<E.b, E.c>>)
      [] E.op = "receive" -> KReceive(E.a)
      [] E.op = "forget" -> KForget(E.a, E.b)
      [] E.op = "opendir" -> KOpendir(E.a, E.b)
      [] E.op = "releasedir" -> KReleasedir(E.b)
      [] E.op = "open" -> KOpen(E.a)
      [] E.op = "release" -> KRelease(E.a)

Refreshes == {"source_dir", "remove", "publish_ordinary", "publish"}

TInit ==
    /\ t = [node |-> [s \in Slots |-> IF s = Root THEN Node(Root, G0, TRUE) ELSE Free],
            born |-> [s \in Slots |-> IF s = Root THEN G0 ELSE 0],
            dirs |-> [h \in Handles |-> Closed],
            panic |-> ""]
    /\ kref = [s \in Slots |-> Zero]
    /\ reply = [s \in Slots |-> Zero]
    /\ kopen = [s \in Slots |-> Zero]
    /\ i = 1
    /\ ph = "run"
    /\ rep = {}

TNext ==
    /\ i <= Len(Trace)
    /\ \/ /\ ph = "run"
          /\ Ev.op \notin Refreshes
          /\ KStep(Ev)
          /\ ph' = "done"
          /\ UNCHANGED <<i, rep>>
       \/ /\ ph = "run"
          /\ Ev.op \in Refreshes
          /\ \/ TRemove(Obs(Ev)) /\ UNCHANGED rep
             \/ TBirth(Obs(Ev)) /\ UNCHANGED rep
             \/ TRepublish
          /\ UNCHANGED <<kref, reply, kopen, i, ph>>
       \/ /\ ph = "done" \/ Ev.op \in Refreshes
          /\ Proj(t) = Obs(Ev)
          /\ i' = i + 1
          /\ ph' = "run"
          /\ rep' = {}
          /\ UNCHANGED <<t, kref, reply, kopen>>

TSpec == TInit /\ [][TNext]_<<vars, i, ph, rep>>

Unfinished == i <= Len(Trace)
=============================================================================
