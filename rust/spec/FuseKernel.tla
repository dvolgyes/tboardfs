----------------------------- MODULE FuseKernel -----------------------------
(***************************************************************************)
(* The kernel side of the FUSE low-level protocol, composed with the       *)
(* handlers of rust/src/mount.rs and the refresh steps of FuseInodes.       *)
(*                                                                         *)
(* Kernel assumptions, from the libfuse low-level API documentation:       *)
(*  - every successful lookup reply and every readdirplus entry other than *)
(*    "." and ".." adds one to the kernel lookup count of that inode;      *)
(*  - forget never returns more than the kernel holds; it may come while   *)
(*    the inode still has open file or directory handles;                  *)
(*  - requests name only inodes the kernel holds, and the root;            *)
(*  - release and releasedir name the inode given to open or opendir.      *)
(* A lookup reply is in flight between the handler and the kernel, so a    *)
(* forget of earlier lookups can overtake it.                              *)
(***************************************************************************)
EXTENDS FuseInodes

CONSTANTS MaxRef

VARIABLES kref, reply, kopen

vars == <<t, kref, reply, kopen>>

Zero == [gen |-> 0, n |-> 0]

Init ==
    /\ TreeInit
    /\ kref = [s \in Slots |-> Zero]
    /\ reply = [s \in Slots |-> Zero]
    /\ kopen = [s \in Slots |-> Zero]

Known(s) == s = Root \/ kref[s].n > 0
Count(c, s) == IF c[s].n > 0 /\ Live(t, s) /\ c[s].gen = t.node[s].gen THEN c[s].n ELSE 0
Add(c, s) == [c EXCEPT ![s] = [gen |-> t.node[s].gen, n |-> @.n + 1]]
Ready == t.panic = ""

Answer(s, T) ==
    /\ kref[s].n + reply[s].n < MaxRef
    /\ t' = Lookup(T, s)
    /\ reply' = Add(reply, s)

\* Filesystem::lookup
KLookup(p, s) ==
    /\ Ready
    /\ Known(p)
    /\ Visible(t, p)
    /\ t.node[p].dir
    /\ s \in {p, t.node[p].parent} \cup {e[1] : e \in Kids(p)}
    /\ Answer(s, t)
    /\ UNCHANGED <<kref, kopen>>

\* Filesystem::readdirplus, one entry
KReaddirplus(h, e) ==
    /\ Ready
    /\ h \in Open(t)
    /\ t.dirs[h].list # NoList
    /\ e \in t.dirs[h].list.kids
    /\ Live(t, t.dirs[h].ino)
    /\ Live(t, e[1])
    /\ Answer(e[1], t)
    /\ UNCHANGED <<kref, kopen>>

KReceive(s) ==
    /\ reply[s].n > 0
    /\ kref' = [kref EXCEPT ![s] = [gen |-> reply[s].gen,
                                    n |-> IF @.gen = reply[s].gen THEN @.n + 1 ELSE 1]]
    /\ reply' = [reply EXCEPT ![s].n = @ - 1]
    /\ UNCHANGED <<t, kopen>>

\* Filesystem::forget and batch_forget
KForget(s, count) ==
    /\ Ready
    /\ s # Root
    /\ count \in 1..kref[s].n
    /\ t' = Forget(t, s, count)
    /\ kref' = [kref EXCEPT ![s].n = @ - count]
    /\ UNCHANGED <<reply, kopen>>

\* Filesystem::opendir
KOpendir(d, h) ==
    /\ Ready
    /\ Known(d)
    /\ h \in Handles \ Open(t)
    /\ Visible(t, d)
    /\ t.node[d].dir
    /\ t' = Opendir(t, d, h)
    /\ UNCHANGED <<kref, reply, kopen>>

\* Filesystem::releasedir
KReleasedir(h) ==
    /\ Ready
    /\ h \in Open(t)
    /\ t' = Releasedir(t, h)
    /\ UNCHANGED <<kref, reply, kopen>>

\* Filesystem::open
KOpen(s) ==
    /\ Ready
    /\ Known(s)
    /\ kopen[s].n = 0
    /\ Visible(t, s)
    /\ ~t.node[s].dir
    /\ t' = Hold(t, s)
    /\ kopen' = Add(kopen, s)
    /\ UNCHANGED <<kref, reply>>

\* Filesystem::release
KRelease(s) ==
    /\ Ready
    /\ kopen[s].n > 0
    /\ t' = Release(t, s)
    /\ kopen' = [kopen EXCEPT ![s].n = @ - 1]
    /\ UNCHANGED <<kref, reply>>

Kernel ==
    \/ \E p, s \in Slots : KLookup(p, s)
    \/ \E h \in Handles : \E e \in Slots \X (1..MaxBorn) : KReaddirplus(h, e)
    \/ \E s \in Slots : KReceive(s)
    \/ \E s \in Slots, count \in 1..MaxRef : KForget(s, count)
    \/ \E d \in Slots, h \in Handles : KOpendir(d, h)
    \/ \E h \in Handles : KReleasedir(h)
    \/ \E s \in Slots : KOpen(s) \/ KRelease(s)

Next ==
    \/ Refresh /\ UNCHANGED <<kref, reply, kopen>>
    \/ Kernel

Spec == Init /\ [][Next]_vars

(***************************************************************************)
(* Invariants that relate the tree to the kernel.                          *)
(***************************************************************************)

TypeOK ==
    /\ \A s \in Slots : kref[s].n \in 0..MaxRef /\ reply[s].n \in 0..MaxRef
    /\ \A s \in Slots : kopen[s].n \in 0..1

KernelRefsCurrent ==
    \A s \in Slots :
        /\ kref[s].n > 0 => Valid(t, <<s, kref[s].gen>>)
        /\ reply[s].n > 0 => Valid(t, <<s, reply[s].gen>>)
        /\ kopen[s].n > 0 => Valid(t, <<s, kopen[s].gen>>)

LookupsCover ==
    \A s \in Slots \ {Root} : Live(t, s) =>
        t.node[s].lookups >= Count(kref, s) + Count(reply, s)

Retired == {t.dirs[h].list : h \in {g \in Open(t) : t.dirs[g].list # NoList /\ ~Owned(t, t.dirs[g].list)}}

HoldsMatch ==
    \A s \in Slots : Live(t, s) =>
        t.node[s].holds =
            Count(kopen, s)
            + Cardinality({h \in Open(t) : t.dirs[h].ino = s})
            + Cardinality({L \in Retired : <<s, t.node[s].gen>> \in L.kids})

Quiet ==
    /\ Open(t) = {}
    /\ \A s \in Slots \ {Root} : kref[s].n = 0 /\ reply[s].n = 0 /\ kopen[s].n = 0

NoLeak ==
    Quiet => \A s \in Slots : Live(t, s) =>
        /\ t.node[s].link = "A"
        /\ t.node[s].holds = 0
        /\ s # Root => t.node[s].lookups = 0

Invariant ==
    /\ TypeOK
    /\ TreeInvariant
    /\ KernelRefsCurrent
    /\ LookupsCover
    /\ HoldsMatch
    /\ NoLeak
=============================================================================
