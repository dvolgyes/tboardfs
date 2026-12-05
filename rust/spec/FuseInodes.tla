----------------------------- MODULE FuseInodes -----------------------------
(***************************************************************************)
(* Inode lifetime of rust/src/mount/tree.rs.                               *)
(*                                                                         *)
(* Every Tree method runs under the State mutex, so each operator below is *)
(* one atomic step over the whole tree value t.  Operators take and return *)
(* a tree value, which keeps the call structure of tree.rs visible.  A     *)
(* failed expect, unreachable or underflow in the Rust code sets t.panic.  *)
(*                                                                         *)
(* Abstractions: names are dropped, a listing is the set of its entries as *)
(* <<slot, generation>> pairs, an Arc<Listing> is identified by           *)
(* <<owner slot, owner generation, version>>, strong_count is the number   *)
(* of folders and open directory handles that refer to that identity, and *)
(* the free-slot stack is a set from which any slot can be reused.         *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS N, H, MaxBorn, MaxVer, Free, NoList, Closed

Slots == 1..N
Handles == 1..H
Root == 1

VARIABLE t

Node(parent, gen, dir) ==
    [parent |-> parent, gen |-> gen, link |-> "A", dir |-> dir,
     lookups |-> 0, holds |-> 0, children |-> 0, list |-> NoList, ver |-> 0]

TreeInit ==
    t = [node |-> [s \in Slots |-> IF s = Root THEN Node(Root, 1, TRUE) ELSE Free],
         born |-> [s \in Slots |-> IF s = Root THEN 1 ELSE 0],
         dirs |-> [h \in Handles |-> Closed],
         panic |-> ""]

Live(T, s) == T.node[s] # Free
Valid(T, e) == Live(T, e[1]) /\ T.node[e[1]].gen = e[2]
Fail(T, msg) == IF T.panic = "" THEN [T EXCEPT !.panic = msg] ELSE T

Open(T) == {h \in Handles : T.dirs[h] # Closed}
Owned(T, L) == Valid(T, <<L.at[1], L.at[2]>>) /\ T.node[L.at[1]].list = L
Shares(T, L) == Cardinality({h \in Open(T) : T.dirs[h].list = L})
Refs(T, L) == Shares(T, L) + (IF Owned(T, L) THEN 1 ELSE 0)

RECURSIVE Each(_, _, _)
Each(Op(_, _), T, S) ==
    IF S = {} THEN T
    ELSE LET e == CHOOSE x \in S : \A y \in S : x[1] <= y[1]
         IN Each(Op, Op(T, e), S \ {e})

RECURSIVE Up(_, _, _)
Up(T, s, d) ==
    /\ Live(T, s)
    /\ T.node[s].link = "A"
    /\ s = Root \/ (d > 0 /\ Up(T, T.node[s].parent, d - 1))

\* Tree::visible
Visible(T, s) == Up(T, s, N)

RECURSIVE Collect(_, _), Prune(_, _), Reclaim(_, _), Detach(_, _), DetachEntry(_, _)

\* Tree::collect
Collect(T, s) ==
    IF T.panic # "" THEN T
    ELSE IF ~Live(T, s) THEN Fail(T, "collect: dead inode")
    ELSE LET n == T.node[s] IN
        IF n.link = "A" \/ n.lookups # 0 \/ n.holds # 0 THEN T
        ELSE LET P == IF n.link = "D" THEN Prune(T, s) ELSE T IN
            IF P.panic # "" \/ ~Live(P, s) THEN P
            ELSE IF P.node[s].children = 0 THEN Reclaim(P, s)
            ELSE P

\* Tree::collect, Detached branch
Prune(T, s) ==
    LET L == T.node[s].list
        U == [T EXCEPT !.node[s].link = "P", !.node[s].list = NoList]
    IN IF L = NoList THEN U
       ELSE IF Refs(U, L) > 0 THEN Fail(U, "collect: no open directory snapshots")
       ELSE Each(DetachEntry, U, L.kids)

\* Tree::collect, slot release
Reclaim(T, s) ==
    LET p == T.node[s].parent IN
    IF ~Live(T, p) THEN Fail(T, "collect: dead parent")
    ELSE IF T.node[p].children = 0 THEN Fail(T, "collect: children underflow")
    ELSE Collect([T EXCEPT !.node[s] = Free, !.node[p].children = @ - 1], p)

\* Tree::detach
Detach(T, s) ==
    IF ~Live(T, s) THEN Fail(T, "detach: dead inode")
    ELSE Collect([T EXCEPT !.node[s].link = "D"], s)

DetachEntry(T, e) ==
    IF ~Valid(T, e) THEN Fail(T, "detach: stale entry") ELSE Detach(T, e[1])

\* Tree::hold
Hold(T, s) ==
    IF ~Live(T, s) THEN Fail(T, "hold: dead inode")
    ELSE [T EXCEPT !.node[s].holds = @ + 1]

HoldEntry(T, e) ==
    IF ~Valid(T, e) THEN Fail(T, "hold: stale entry") ELSE Hold(T, e[1])

\* Tree::release
Release(T, s) ==
    IF ~Live(T, s) THEN Fail(T, "release: dead inode")
    ELSE IF T.node[s].holds = 0 THEN Fail(T, "release: holds underflow")
    ELSE Collect([T EXCEPT !.node[s].holds = @ - 1], s)

ReleaseEntry(T, e) ==
    IF ~Valid(T, e) THEN Fail(T, "release: stale entry") ELSE Release(T, e[1])

\* Tree::replace, returning the new tree and the taken entries
Replace(T, p) ==
    LET L == T.node[p].list
        U == [T EXCEPT !.node[p].list = NoList]
    IN IF L = NoList THEN <<U, {}>>
       ELSE IF Refs(U, L) > 0 THEN <<Each(HoldEntry, U, L.kids), L.kids>>
       ELSE <<U, L.kids>>

\* Folder::children = (!list.is_empty()).then(|| Arc::new(list))
SetList(T, p, kids) ==
    LET n == T.node[p] IN
    [T EXCEPT !.node[p].ver = n.ver + 1,
              !.node[p].list = IF kids = {} THEN NoList
                               ELSE [at |-> <<p, n.gen, n.ver + 1>>, kids |-> kids]]

\* Tree::lookup
Lookup(T, s) ==
    IF ~Live(T, s) THEN Fail(T, "lookup: dead inode")
    ELSE [T EXCEPT !.node[s].lookups = @ + 1]

\* Tree::forget
Forget(T, s, count) ==
    IF s = Root \/ ~Live(T, s) THEN T
    ELSE LET l == T.node[s].lookups
         IN Collect([T EXCEPT !.node[s].lookups = IF count > l THEN 0 ELSE l - count], s)

\* Tree::opendir
Opendir(T, d, h) ==
    Hold([T EXCEPT !.dirs[h] = [ino |-> d, gen |-> T.node[d].gen, list |-> T.node[d].list]], d)

\* Tree::releasedir
Releasedir(T, h) ==
    LET D == T.dirs[h]
        U == [T EXCEPT !.dirs[h] = Closed]
        V == IF D.list # NoList /\ Refs(U, D.list) = 0
             THEN Each(ReleaseEntry, U, D.list.kids)
             ELSE U
    IN Release(V, D.ino)

Kids(p) == IF Live(t, p) /\ t.node[p].dir /\ t.node[p].list # NoList
           THEN t.node[p].list.kids ELSE {}

Mutable(p) ==
    /\ t.panic = ""
    /\ Live(t, p)
    /\ t.node[p].dir
    /\ t.node[p].link # "P"
    /\ t.node[p].ver < MaxVer

(***************************************************************************)
(* Refresh steps.  Tree::source_dir, publish, publish_ordinary, remove and *)
(* insert_name_map each take the listing once and then push or detach     *)
(* entries under the same lock; a sequence of the steps below reaches the *)
(* same tree, because the second take finds an unshared Arc.               *)
(***************************************************************************)

\* Tree::push with generation g; tree.rs takes g from a counter
Birth(p, s, dir, g) ==
    /\ Mutable(p)
    /\ ~Live(t, s)
    /\ g > t.born[s]
    /\ LET R == Replace(t, p)
           T == [R[1] EXCEPT !.node[s] = Node(p, g, dir),
                             !.born[s] = g,
                             !.node[p].children = @ + 1]
       IN t' = SetList(T, p, R[2] \cup {<<s, g>>})

AddChild(p, s, dir) == t.born[s] < MaxBorn /\ Birth(p, s, dir, t.born[s] + 1)

RemoveChild(p, e) ==
    /\ Mutable(p)
    /\ e \in Kids(p)
    /\ LET R == Replace(t, p)
       IN t' = DetachEntry(SetList(R[1], p, R[2] \ {e}), e)

Republish(p) ==
    /\ Mutable(p)
    /\ t.node[p].list # NoList
    /\ LET R == Replace(t, p)
       IN t' = SetList(R[1], p, R[2])

Refresh ==
    \/ \E p, s \in Slots, dir \in BOOLEAN : AddChild(p, s, dir)
    \/ \E p \in Slots : \E e \in Kids(p) : RemoveChild(p, e)
    \/ \E p \in Slots : Republish(p)

(***************************************************************************)
(* Tree invariants.                                                        *)
(***************************************************************************)

NoPanic == t.panic = ""

ParentsLive == \A s \in Slots : Live(t, s) => Live(t, t.node[s].parent)

ChildCounts ==
    \A p \in Slots : Live(t, p) =>
        t.node[p].children = Cardinality({s \in Slots \ {Root} : Live(t, s) /\ t.node[s].parent = p})

ListingsCurrent ==
    \A p \in Slots : Live(t, p) /\ t.node[p].list # NoList =>
        /\ t.node[p].list.at = <<p, t.node[p].gen, t.node[p].ver>>
        /\ \A e \in t.node[p].list.kids : Valid(t, e) /\ t.node[e[1]].parent = p

SnapshotsCurrent ==
    \A h \in Open(t) :
        /\ Valid(t, <<t.dirs[h].ino, t.dirs[h].gen>>)
        /\ t.dirs[h].list # NoList => \A e \in t.dirs[h].list.kids : Valid(t, e)

SharedListingHeld ==
    \A p \in Slots : Live(t, p) /\ t.node[p].list # NoList /\ Refs(t, t.node[p].list) > 1 =>
        t.node[p].holds > 0

TreeInvariant ==
    /\ NoPanic
    /\ ParentsLive
    /\ ChildCounts
    /\ ListingsCurrent
    /\ SnapshotsCurrent
    /\ SharedListingHeld
=============================================================================
