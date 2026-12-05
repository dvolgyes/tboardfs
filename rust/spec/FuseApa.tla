------------------------------ MODULE FuseApa -------------------------------
(***************************************************************************)
(* FuseKernel without recursion, CHOOSE or bounds on counters, for the     *)
(* Apalache inductive-invariant check.  FuseApaRefine checks with TLC that *)
(* the FuseKernel steps are steps of this spec.                            *)
(*                                                                         *)
(* Tree::collect is a cascade.  Here it is computed in one piece: the      *)
(* pruned set is the closure of the loose detached seeds over their       *)
(* listed kids, and the freed set is built bottom-up from pruned or        *)
(* pruning nodes whose children are all freed.  This equals the cascade    *)
(* when DetachedHeld and PrunedSupported hold.  A listing is identified   *)
(* by its <<slot, generation, version>> triple.                            *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Apalache

CONSTANTS
    \* @type: Int;
    N,
    \* @type: Int;
    H

(*
  @typeAlias: entry = <<Int, Int>>;
  @typeAlias: at = <<Int, Int, Int>>;
  @typeAlias: node = { live: Bool, parent: Int, gen: Int, link: Str, dir: Bool,
                       lookups: Int, holds: Int, children: Int, ver: Int,
                       has: Bool, at: $at, kids: Set($entry) };
  @typeAlias: hd = { open: Bool, ino: Int, gen: Int, has: Bool, at: $at, kids: Set($entry) };
  @typeAlias: tree = { node: Int -> $node, born: Int -> Int, dirs: Int -> $hd, panic: Bool };
  @typeAlias: ref = { gen: Int, n: Int };
  @typeAlias: refs = Int -> $ref;
*)
FuseApaAliases == TRUE

VARIABLES
    \* @type: $tree;
    t,
    \* @type: $refs;
    kref,
    \* @type: $refs;
    reply,
    \* @type: $refs;
    kopen

vars == <<t, kref, reply, kopen>>

Root == 1
Slots == 1..N
Handles == 1..H

\* @type: $at;
NoAt == <<0, 0, 0>>

\* @type: $node;
Dead == [live |-> FALSE, parent |-> 0, gen |-> 0, link |-> "F", dir |-> FALSE,
         lookups |-> 0, holds |-> 0, children |-> 0, ver |-> 0,
         has |-> FALSE, at |-> NoAt, kids |-> {}]

\* @type: $hd;
Shut == [open |-> FALSE, ino |-> 0, gen |-> 0, has |-> FALSE, at |-> NoAt, kids |-> {}]

\* @type: (Int, Int, Bool) => $node;
Fresh(p, g, dir) ==
    [live |-> TRUE, parent |-> p, gen |-> g, link |-> "A", dir |-> dir,
     lookups |-> 0, holds |-> 0, children |-> 0, ver |-> 0,
     has |-> FALSE, at |-> NoAt, kids |-> {}]

\* @type: $ref;
Zero == [gen |-> 0, n |-> 0]

\* @type: ($tree, Int) => Bool;
Live(T, s) == s \in Slots /\ T.node[s].live

\* @type: ($tree, $entry) => Bool;
Valid(T, e) == Live(T, e[1]) /\ T.node[e[1]].gen = e[2]

\* @type: $tree => Set(Int);
Open(T) == {h \in Handles : T.dirs[h].open}

\* @type: ($tree, $at) => Int;
Shares(T, at) == Cardinality({h \in Open(T) : T.dirs[h].has /\ T.dirs[h].at = at})

\* @type: ($tree, $at) => Bool;
Owned(T, at) == Live(T, at[1]) /\ T.node[at[1]].gen = at[2] /\ T.node[at[1]].has /\ T.node[at[1]].at = at

\* @type: ($tree, $at) => Int;
Refs(T, at) == Shares(T, at) + (IF Owned(T, at) THEN 1 ELSE 0)

\* @type: ($tree, Int) => Set(Int);
KidSlots(T, x) == {e[1] : e \in T.node[x].kids}

\* @type: ($tree, Int) => Bool;
Loose(T, x) == Live(T, x) /\ T.node[x].lookups = 0 /\ T.node[x].holds = 0

\* @type: ($tree, Int) => Set(Int);
LiveKids(T, x) == {c \in Slots \ {Root} : Live(T, c) /\ T.node[c].parent = x}

\* Tree::visible
\* @type: ($tree, Int) => Bool;
Visible(T, s) ==
    LET \* @type: (<<Int, Bool, Bool>>, Int) => <<Int, Bool, Bool>>;
        Hop(a, k) ==
            IF a[3] THEN a
            ELSE IF ~Live(T, a[1]) \/ T.node[a[1]].link # "A" THEN <<a[1], FALSE, TRUE>>
            ELSE IF a[1] = Root THEN <<a[1], TRUE, TRUE>>
            ELSE <<T.node[a[1]].parent, FALSE, FALSE>>
    IN ApaFoldSet(Hop, <<s, FALSE, FALSE>>, 0..N)[2]

\* the parent chain of a live slot reaches the root
\* @type: ($tree, Int) => Bool;
Rooted(T, s) ==
    LET \* @type: (<<Int, Bool>>, Int) => <<Int, Bool>>;
        Hop(a, k) ==
            IF a[2] \/ ~Live(T, a[1]) THEN a
            ELSE IF a[1] = Root THEN <<a[1], TRUE>>
            ELSE <<T.node[a[1]].parent, FALSE>>
    IN ApaFoldSet(Hop, <<s, FALSE>>, 0..N)[2]

\* @type: ($tree, Bool) => $tree;
Fail(T, b) == [T EXCEPT !.panic = T.panic \/ b]

\* Tree::collect from every seed: prune, detach listed kids, reclaim
\* @type: ($tree, Set(Int)) => $tree;
Collect(U, Seeds) ==
    LET Start == {x \in Seeds : Loose(U, x) /\ U.node[x].link = "D"}
        \* @type: (Set(Int), Int) => Set(Int);
        GrowP(P, k) == P \cup {y \in Slots : Loose(U, y) /\ \E x \in P : y \in KidSlots(U, x)}
        PR == ApaFoldSet(GrowP, Start, 1..N)
        DN == {y \in Slots : \E x \in PR : y \in KidSlots(U, x)}
        Cand(x) == x # Root /\ Loose(U, x) /\ (x \in PR \/ U.node[x].link = "P")
        \* @type: (Set(Int), Int) => Set(Int);
        GrowF(F, k) == {x \in Slots : Cand(x) /\ LiveKids(U, x) \subseteq F}
        FR == ApaFoldSet(GrowF, {}, 0..N)
        Gone(p) == Cardinality({c \in FR : U.node[c].parent = p})
        Bad == \/ \E x \in Seeds : ~Live(U, x)
               \/ \E x \in PR : U.node[x].has /\ Shares(U, U.node[x].at) > 0
               \/ \E x \in PR : \E e \in U.node[x].kids : ~Valid(U, e)
               \/ \E x \in FR : ~Live(U, U.node[x].parent)
               \/ \E p \in Slots : Live(U, p) /\ U.node[p].children < Gone(p)
    IN [U EXCEPT
          !.panic = U.panic \/ Bad,
          !.node = [s \in Slots |->
              IF s \in FR THEN Dead
              ELSE [U.node[s] EXCEPT
                      !.link = IF s \in PR THEN "P" ELSE IF s \in DN THEN "D" ELSE @,
                      !.has = IF s \in PR THEN FALSE ELSE @,
                      !.at = IF s \in PR THEN NoAt ELSE @,
                      !.kids = IF s \in PR THEN {} ELSE @,
                      !.children = @ - Gone(s)]]]

\* @type: (Set($entry), Int) => Int;
Times(K, s) == Cardinality({e \in K : e[1] = s})

\* Tree::hold for every entry of a listing
\* @type: ($tree, Set($entry)) => $tree;
HoldAll(T, K) ==
    [Fail(T, \E e \in K : ~Valid(T, e)) EXCEPT
        !.node = [s \in Slots |-> [T.node[s] EXCEPT !.holds = @ + Times(K, s)]]]

\* Tree::release for every entry of a listing, then collect
\* @type: ($tree, Set($entry)) => $tree;
ReleaseAll(T, K) ==
    LET Bad == \E e \in K : ~Valid(T, e) \/ T.node[e[1]].holds < Times(K, e[1])
        U == [Fail(T, Bad) EXCEPT
                !.node = [s \in Slots |-> [T.node[s] EXCEPT !.holds = @ - Times(K, s)]]]
    IN Collect(U, {e[1] : e \in K})

\* Tree::hold
\* @type: ($tree, Int) => $tree;
Hold(T, s) ==
    [Fail(T, ~Live(T, s)) EXCEPT !.node[s].holds = @ + 1]

\* Tree::release
\* @type: ($tree, Int) => $tree;
Release(T, s) ==
    Collect([Fail(T, ~Live(T, s) \/ T.node[s].holds = 0) EXCEPT !.node[s].holds = @ - 1], {s})

\* Tree::detach
\* @type: ($tree, $entry) => $tree;
Detach(T, e) ==
    Collect([Fail(T, ~Valid(T, e)) EXCEPT !.node[e[1]].link = "D"], {e[1]})

\* Tree::replace, returning the new tree and the taken entries
\* @type: ($tree, Int) => <<$tree, Set($entry)>>;
Replace(T, p) ==
    LET n == T.node[p]
        U == [T EXCEPT !.node[p].has = FALSE, !.node[p].at = NoAt, !.node[p].kids = {}]
    IN IF n.has /\ Refs(U, n.at) > 0 THEN <<HoldAll(U, n.kids), n.kids>>
       ELSE <<U, n.kids>>

\* Folder::children = (!list.is_empty()).then(|| Arc::new(list))
\* @type: ($tree, Int, Set($entry)) => $tree;
SetList(T, p, K) ==
    LET n == T.node[p] IN
    [T EXCEPT !.node[p].ver = n.ver + 1,
              !.node[p].has = K # {},
              !.node[p].at = IF K = {} THEN NoAt ELSE <<p, n.gen, n.ver + 1>>,
              !.node[p].kids = K]

\* Tree::lookup
\* @type: ($tree, Int) => $tree;
Lookup(T, s) == [Fail(T, ~Live(T, s)) EXCEPT !.node[s].lookups = @ + 1]

\* Tree::forget
\* @type: ($tree, Int, Int) => $tree;
Forget(T, s, count) ==
    IF s = Root \/ ~Live(T, s) THEN T
    ELSE LET l == T.node[s].lookups
         IN Collect([T EXCEPT !.node[s].lookups = IF count > l THEN 0 ELSE l - count], {s})

\* Tree::opendir
\* @type: ($tree, Int, Int) => $tree;
Opendir(T, d, h) ==
    LET n == T.node[d] IN
    Hold([T EXCEPT !.dirs[h] = [open |-> TRUE, ino |-> d, gen |-> n.gen,
                                has |-> n.has, at |-> n.at, kids |-> n.kids]], d)

\* Tree::releasedir
\* @type: ($tree, Int) => $tree;
Releasedir(T, h) ==
    LET D == T.dirs[h]
        U == [T EXCEPT !.dirs[h] = Shut]
        V == IF D.has /\ Refs(U, D.at) = 0 THEN ReleaseAll(U, D.kids) ELSE U
    IN Release(V, D.ino)

Kids(p) == IF Live(t, p) /\ t.node[p].dir THEN t.node[p].kids ELSE {}

Mutable(p) ==
    /\ ~t.panic
    /\ Live(t, p)
    /\ t.node[p].dir
    /\ t.node[p].link # "P"

\* Tree::push; tree.rs takes the generation from a counter
AddChild(p, s, dir) ==
    /\ Mutable(p)
    /\ ~Live(t, s)
    /\ LET R == Replace(t, p)
           g == t.born[s] + 1
           T == [R[1] EXCEPT !.node[s] = Fresh(p, g, dir),
                             !.born[s] = g,
                             !.node[p].children = @ + 1]
       IN t' = SetList(T, p, R[2] \cup {<<s, g>>})

RemoveChild(p, e) ==
    /\ Mutable(p)
    /\ e \in Kids(p)
    /\ LET R == Replace(t, p)
       IN t' = Detach(SetList(R[1], p, R[2] \ {e}), e)

Republish(p) ==
    /\ Mutable(p)
    /\ t.node[p].has
    /\ LET R == Replace(t, p)
       IN t' = SetList(R[1], p, R[2])

Refresh ==
    \/ \E p, s \in Slots, dir \in BOOLEAN : AddChild(p, s, dir)
    \/ \E p \in Slots : \E e \in Kids(p) : RemoveChild(p, e)
    \/ \E p \in Slots : Republish(p)

Known(s) == s = Root \/ kref[s].n > 0

\* @type: ($refs, Int) => Int;
Count(c, s) == IF c[s].n > 0 /\ Live(t, s) /\ c[s].gen = t.node[s].gen THEN c[s].n ELSE 0

\* @type: ($refs, Int) => $refs;
Add(c, s) == [c EXCEPT ![s] = [gen |-> t.node[s].gen, n |-> @.n + 1]]

Ready == ~t.panic

\* @type: (Int, $tree) => Bool;
Answer(s, T) ==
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
    /\ e \in t.dirs[h].kids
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
    /\ 1 <= count /\ count <= kref[s].n
    /\ t' = Forget(t, s, count)
    /\ kref' = [kref EXCEPT ![s].n = @ - count]
    /\ UNCHANGED <<reply, kopen>>

\* Filesystem::opendir
KOpendir(d, h) ==
    /\ Ready
    /\ Known(d)
    /\ ~t.dirs[h].open
    /\ Visible(t, d)
    /\ t.node[d].dir
    /\ t' = Opendir(t, d, h)
    /\ UNCHANGED <<kref, reply, kopen>>

\* Filesystem::releasedir
KReleasedir(h) ==
    /\ Ready
    /\ t.dirs[h].open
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

\* every kernel step except forget, whose count TLC cannot enumerate
Bounded ==
    \/ \E p, s \in Slots : KLookup(p, s)
    \/ \E h \in Handles : \E e \in t.dirs[h].kids : KReaddirplus(h, e)
    \/ \E s \in Slots : KReceive(s)
    \/ \E d \in Slots, h \in Handles : KOpendir(d, h)
    \/ \E h \in Handles : KReleasedir(h)
    \/ \E s \in Slots : KOpen(s) \/ KRelease(s)

Kernel ==
    \/ Bounded
    \/ \E s \in Slots : \E count \in Int : KForget(s, count)

Init ==
    /\ t = [node |-> [s \in Slots |-> IF s = Root THEN [Fresh(Root, 1, TRUE) EXCEPT !.parent = Root]
                                      ELSE Dead],
            born |-> [s \in Slots |-> IF s = Root THEN 1 ELSE 0],
            dirs |-> [h \in Handles |-> Shut],
            panic |-> FALSE]
    /\ kref = [s \in Slots |-> Zero]
    /\ reply = [s \in Slots |-> Zero]
    /\ kopen = [s \in Slots |-> Zero]

Next ==
    \/ Refresh /\ UNCHANGED <<kref, reply, kopen>>
    \/ Kernel

Spec == Init /\ [][Next]_vars

(***************************************************************************)
(* The invariants of FuseInodes and FuseKernel.                            *)
(***************************************************************************)

NoPanic == ~t.panic

ParentsLive == \A s \in Slots : Live(t, s) => Live(t, t.node[s].parent)

ChildCounts ==
    \A p \in Slots : Live(t, p) => t.node[p].children = Cardinality(LiveKids(t, p))

ListingsCurrent ==
    \A p \in Slots : Live(t, p) /\ t.node[p].has =>
        /\ t.node[p].at = <<p, t.node[p].gen, t.node[p].ver>>
        /\ \A e \in t.node[p].kids : Valid(t, e) /\ t.node[e[1]].parent = p

SnapshotsCurrent ==
    \A h \in Open(t) :
        /\ Valid(t, <<t.dirs[h].ino, t.dirs[h].gen>>)
        /\ t.dirs[h].has => \A e \in t.dirs[h].kids : Valid(t, e)

SharedListingHeld ==
    \A p \in Slots : Live(t, p) /\ t.node[p].has /\ Refs(t, t.node[p].at) > 1 =>
        t.node[p].holds > 0

KernelRefsCurrent ==
    \A s \in Slots :
        /\ kref[s].n > 0 => Valid(t, <<s, kref[s].gen>>)
        /\ reply[s].n > 0 => Valid(t, <<s, reply[s].gen>>)
        /\ kopen[s].n > 0 => Valid(t, <<s, kopen[s].gen>>)

LookupsCover ==
    \A s \in Slots \ {Root} : Live(t, s) =>
        t.node[s].lookups >= Count(kref, s) + Count(reply, s)

\* the retired listings that hold slot s: snapshots no folder owns
Retired(s) ==
    {t.dirs[h].at : h \in {g \in Open(t) : t.dirs[g].has /\ ~Owned(t, t.dirs[g].at)
                                          /\ <<s, t.node[s].gen>> \in t.dirs[g].kids}}

HoldsMatch ==
    \A s \in Slots : Live(t, s) =>
        t.node[s].holds =
            Count(kopen, s)
            + Cardinality({h \in Open(t) : t.dirs[h].ino = s})
            + Cardinality(Retired(s))

Quiet ==
    /\ Open(t) = {}
    /\ \A s \in Slots \ {Root} : kref[s].n = 0 /\ reply[s].n = 0 /\ kopen[s].n = 0

NoLeak ==
    Quiet => \A s \in Slots : Live(t, s) =>
        /\ t.node[s].link = "A"
        /\ t.node[s].holds = 0
        /\ s # Root => t.node[s].lookups = 0

Safety ==
    /\ NoPanic
    /\ ParentsLive
    /\ ChildCounts
    /\ ListingsCurrent
    /\ SnapshotsCurrent
    /\ SharedListingHeld
    /\ KernelRefsCurrent
    /\ LookupsCover
    /\ HoldsMatch
    /\ NoLeak

(***************************************************************************)
(* The strengthening that makes Safety inductive.                          *)
(***************************************************************************)

TypeOK ==
    /\ DOMAIN t.node = Slots
    /\ DOMAIN t.born = Slots
    /\ DOMAIN t.dirs = Handles
    /\ DOMAIN kref = Slots
    /\ DOMAIN reply = Slots
    /\ DOMAIN kopen = Slots
    /\ \A s \in Slots :
        /\ t.born[s] >= 0
        /\ kref[s].n >= 0
        /\ reply[s].n >= 0
        /\ kopen[s].n \in {0, 1}
    /\ \A s \in Slots : Live(t, s) =>
        LET n == t.node[s] IN
        /\ n.parent \in Slots
        /\ n.gen = t.born[s]
        /\ n.gen >= 1
        /\ n.link \in {"A", "D", "P"}
        /\ n.lookups >= 0
        /\ n.holds >= 0
        /\ n.children >= 0
        /\ n.ver >= 0
    /\ \A h \in Open(t) : t.dirs[h].ino \in Slots

RootOK ==
    /\ Live(t, Root)
    /\ t.node[Root].parent = Root
    /\ t.node[Root].link = "A"
    /\ t.node[Root].dir

Acyclic == \A s \in Slots : Live(t, s) => Rooted(t, s)

\* a folder has a listing exactly when it has entries; files and pruned nodes have none
ListShape ==
    \A p \in Slots : Live(t, p) =>
        IF t.node[p].has
        THEN t.node[p].kids # {} /\ t.node[p].dir /\ t.node[p].link # "P" /\ 1 <= t.node[p].ver
        ELSE t.node[p].kids = {} /\ t.node[p].at = NoAt

\* attached nodes are exactly the entries of their parent's listing
Attached ==
    \A c \in Slots \ {Root} : Live(t, c) =>
        (t.node[c].link = "A" <=> <<c, t.node[c].gen>> \in t.node[t.node[c].parent].kids)

ListedAttached ==
    \A p \in Slots : Live(t, p) => \A e \in t.node[p].kids : t.node[e[1]].link = "A"

\* Tree::collect prunes a detached node as soon as it is loose
DetachedHeld == \A s \in Slots : Live(t, s) /\ t.node[s].link = "D" => ~Loose(t, s)

\* Tree::collect frees a pruned node as soon as it is loose and childless
PrunedSupported ==
    \A s \in Slots : Live(t, s) /\ t.node[s].link = "P" /\ Loose(t, s) => LiveKids(t, s) # {}

\* a handle keeps a listing of its own folder, taken at or before the current version
HandleShape ==
    \A h \in Open(t) :
        LET D == t.dirs[h] IN
        IF D.has
        THEN /\ D.kids # {}
             /\ D.at[1] = D.ino
             /\ D.at[2] = D.gen
             /\ 1 <= D.at[3]
             /\ D.at[3] <= t.node[D.ino].ver
             /\ D.at[3] = t.node[D.ino].ver => Owned(t, D.at)
        ELSE D.kids = {} /\ D.at = NoAt

\* one identity, one listing
SameListing ==
    \A h \in Open(t) : t.dirs[h].has =>
        /\ Owned(t, t.dirs[h].at) => t.dirs[h].kids = t.node[t.dirs[h].ino].kids
        /\ \A g \in Open(t) : t.dirs[g].has /\ t.dirs[g].at = t.dirs[h].at =>
                                  t.dirs[g].kids = t.dirs[h].kids

LookupsMatch ==
    \A s \in Slots \ {Root} : Live(t, s) =>
        t.node[s].lookups = Count(kref, s) + Count(reply, s)

IndInv ==
    /\ TypeOK
    /\ Safety
    /\ RootOK
    /\ Acyclic
    /\ ListShape
    /\ Attached
    /\ ListedAttached
    /\ DetachedHeld
    /\ PrunedSupported
    /\ HandleShape
    /\ SameListing
    /\ LookupsMatch

\* the Apalache start state for the consecution check: any state of IndInv
IndInit ==
    /\ t = Gen(N)
    /\ kref = Gen(N)
    /\ reply = Gen(N)
    /\ kopen = Gen(N)
    /\ IndInv
=============================================================================
