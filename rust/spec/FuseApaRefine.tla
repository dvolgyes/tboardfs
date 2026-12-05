--------------------------- MODULE FuseApaRefine ----------------------------
(***************************************************************************)
(* Links FuseKernel to FuseApa.  Under the state mapping below, every      *)
(* FuseKernel step must be a FuseApa step (Refines), and every reachable   *)
(* FuseKernel state must satisfy the inductive invariant (Inductive).      *)
(* Together with the Apalache proof that FuseApa!IndInv is inductive, this *)
(* shows Safety for every behavior of FuseKernel without the MaxBorn,     *)
(* MaxVer and MaxRef bounds, for the slot and handle counts checked here.  *)
(***************************************************************************)
EXTENDS FuseKernel

NoAt == <<0, 0, 0>>

Dead == [live |-> FALSE, parent |-> 0, gen |-> 0, link |-> "F", dir |-> FALSE,
         lookups |-> 0, holds |-> 0, children |-> 0, ver |-> 0,
         has |-> FALSE, at |-> NoAt, kids |-> {}]

Shut == [open |-> FALSE, ino |-> 0, gen |-> 0, has |-> FALSE, at |-> NoAt, kids |-> {}]

At(L) == IF L = NoList THEN NoAt ELSE L.at
Entries(L) == IF L = NoList THEN {} ELSE L.kids

MapNode(n) ==
    IF n = Free THEN Dead
    ELSE [live |-> TRUE, parent |-> n.parent, gen |-> n.gen, link |-> n.link, dir |-> n.dir,
          lookups |-> n.lookups, holds |-> n.holds, children |-> n.children, ver |-> n.ver,
          has |-> n.list # NoList, at |-> At(n.list), kids |-> Entries(n.list)]

MapDir(D) ==
    IF D = Closed THEN Shut
    ELSE [open |-> TRUE, ino |-> D.ino, gen |-> D.gen,
          has |-> D.list # NoList, at |-> At(D.list), kids |-> Entries(D.list)]

MapT ==
    [node |-> [s \in Slots |-> MapNode(t.node[s])],
     born |-> t.born,
     dirs |-> [h \in Handles |-> MapDir(t.dirs[h])],
     panic |-> t.panic # ""]

FA == INSTANCE FuseApa WITH t <- MapT

\* KForget takes its count from the step, because TLC cannot search Int
Sim ==
    \/ FA!Refresh /\ UNCHANGED <<kref, reply, kopen>>
    \/ FA!Bounded
    \/ \E s \in Slots : FA!KForget(s, kref[s].n - kref'[s].n)

Refines == [][Sim]_vars

Inductive == FA!IndInv
=============================================================================
