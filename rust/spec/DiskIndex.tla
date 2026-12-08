---- MODULE DiskIndex ----
\* Model of the shared disk index cache in rust/src/disk_index.rs: mount
\* processes share one cache directory. A Build holds the directory flock;
\* its writers stage <key>.tmp files and rename them over <key>, and
\* Budget::evict_for unlinks the oldest entries to stay within max_bytes.
\* Readers take no lock; a reader that finds a damaged entry discards it only
\* when it gets the flock and the name still refers to the inode it read.
\*
\* Each step holds the Budget mutex or makes one system call, so it is one
\* atomic step. A key is the stamp of one source file, so its index always
\* has the same size, Size(k), and source mtime, Mt(k). One size unit is the
\* header and footer (OVERHEAD), each record adds one unit. Inodes are never
\* reused: a reader keeps its inode open, which pins the number.

EXTENDS Integers, FiniteSets, TLC

CONSTANTS Procs, NK, MaxBytes, MaxFiles, MaxCrash, MaxDamage

Keys == 1..NK
Files == 1..MaxFiles
None == 0
Size(k) == 1 + (k % 2)
Mt(k) == k

VARIABLES
    ent, tmp, fsize, fkey, sealed, damaged, next,
    lock, bld, bent, bsz, bmt, used, staged, wf, wlen, rd,
    crashes, damages, panic, miss, lost, younger

vars == <<ent, tmp, fsize, fkey, sealed, damaged, next,
          lock, bld, bent, bsz, bmt, used, staged, wf, wlen, rd,
          crashes, damages, panic, miss, lost, younger>>
disk == <<ent, tmp, fsize, fkey, sealed, damaged, next>>
build == <<bent, bsz, bmt, used, staged>>
flags == <<panic, miss, lost, younger>>

RECURSIVE Sum(_, _)
Sum(S, f) == IF S = {} THEN 0 ELSE LET x == CHOOSE x \in S : TRUE IN f[x] + Sum(S \ {x}, f)

Listed == {k \in Keys : ent[k] # None}

\* Budget::fits: entries at least as new as the incoming one stay.
Fits(p, pending, k) ==
    Sum({e \in bent[p] : e # k /\ bmt[p][e] >= Mt(k)}, bsz[p]) + pending <= MaxBytes

Init ==
    /\ ent = [k \in Keys |-> None]
    /\ tmp = [k \in Keys |-> None]
    /\ fsize = [f \in Files |-> 0]
    /\ fkey = [f \in Files |-> 1]
    /\ sealed = [f \in Files |-> FALSE]
    /\ damaged = [f \in Files |-> "no"]
    /\ next = 1
    /\ lock = "none"
    /\ bld = [p \in Procs |-> FALSE]
    /\ bent = [p \in Procs |-> {}]
    /\ bsz = [p \in Procs |-> [k \in Keys |-> 0]]
    /\ bmt = [p \in Procs |-> [k \in Keys |-> 0]]
    /\ used = [p \in Procs |-> 0]
    /\ staged = [p \in Procs |-> 0]
    /\ wf = [p \in Procs |-> [k \in Keys |-> None]]
    /\ wlen = [p \in Procs |-> [k \in Keys |-> 0]]
    /\ rd = [p \in Procs |-> None]
    /\ crashes = 0
    /\ damages = 0
    /\ panic = FALSE
    /\ miss = FALSE
    /\ lost = FALSE
    /\ younger = FALSE

\* DiskIndex::begin: try_lock, then Budget::scan, which unlinks every
\* <key>.tmp and records the size and header mtime of every <key>.
Begin(p) ==
    /\ ~bld[p]
    /\ lock = "none"
    /\ lock' = p
    /\ bld' = [bld EXCEPT ![p] = TRUE]
    /\ tmp' = [k \in Keys |-> None]
    /\ bent' = [bent EXCEPT ![p] = Listed]
    /\ bsz' = [bsz EXCEPT ![p] = [k \in Keys |-> IF ent[k] # None THEN fsize[ent[k]] ELSE 0]]
    /\ bmt' = [bmt EXCEPT ![p] =
                 [k \in Keys |-> IF ent[k] # None /\ damaged[ent[k]] # "head" THEN Mt(k) ELSE 0]]
    /\ used' = [used EXCEPT ![p] = Sum(Listed, [k \in Keys |-> IF ent[k] # None THEN fsize[ent[k]] ELSE 0])]
    /\ staged' = [staged EXCEPT ![p] = 0]
    /\ UNCHANGED <<ent, fsize, fkey, sealed, damaged, next, wf, wlen, rd, crashes, damages, flags>>

\* Build::write_key: Budget::fits, reserve_staged(OVERHEAD), then create
\* <key>.tmp with O_EXCL and write the header.
Open(p, k) ==
    /\ bld[p]
    /\ wf[p][k] = None
    /\ next <= MaxFiles
    /\ Fits(p, 1, k)
    /\ staged[p] + 1 <= MaxBytes
    /\ tmp[k] = None
    /\ tmp' = [tmp EXCEPT ![k] = next]
    /\ fsize' = [fsize EXCEPT ![next] = 1]
    /\ fkey' = [fkey EXCEPT ![next] = k]
    /\ next' = next + 1
    /\ wf' = [wf EXCEPT ![p][k] = next]
    /\ wlen' = [wlen EXCEPT ![p][k] = 1]
    /\ staged' = [staged EXCEPT ![p] = @ + 1]
    /\ UNCHANGED <<ent, sealed, damaged, lock, bld, bent, bsz, bmt, used, rd, crashes, damages, flags>>

\* Writer::record: reserve_staged for one record, then append it.
Record(p, k) ==
    /\ wf[p][k] # None
    /\ wlen[p][k] < Size(k)
    /\ staged[p] + 1 <= MaxBytes
    /\ wlen' = [wlen EXCEPT ![p][k] = @ + 1]
    /\ staged' = [staged EXCEPT ![p] = @ + 1]
    /\ fsize' = [fsize EXCEPT ![wf[p][k]] = @ + 1]
    /\ UNCHANGED <<ent, tmp, fkey, sealed, damaged, next, lock, bld, bent, bsz, bmt, used, rd,
                   wf, crashes, damages, flags>>

\* The loop of Budget::evict_for: entries sorted newest first, rposition
\* takes the oldest entry other than the incoming key and unlinks its name.
RECURSIVE Evict(_, _, _, _, _)
Evict(p, S, k, target, replaced) ==
    IF S.used - replaced <= target THEN S
    ELSE LET cand == {e \in S.bent : e # k}
         IN IF cand = {} THEN [S EXCEPT !.panic = TRUE]
            ELSE LET e == CHOOSE e \in cand : \A o \in cand : bmt[p][e] <= bmt[p][o]
                 IN IF S.ent[e] = None THEN [S EXCEPT !.miss = TRUE]
                    ELSE Evict(p, [S EXCEPT !.ent[e] = None, !.bent = @ \ {e},
                                            !.used = @ - bsz[p][e],
                                            !.younger = @ \/ bmt[p][e] >= Mt(k)],
                               k, target, replaced)

\* Writer::finish and publish: write the footer, check_temp, evict_for,
\* rename <key>.tmp over <key>, Budget::add; Drop then releases staging.
Publish(p, k) ==
    /\ wf[p][k] # None
    /\ wlen[p][k] = Size(k)
    /\ LET f == wf[p][k]
           len == wlen[p][k]
           replaced == IF k \in bent[p] THEN bsz[p][k] ELSE 0
           S == Evict(p, [ent |-> ent, bent |-> bent[p], used |-> used[p], panic |-> FALSE,
                          miss |-> FALSE, younger |-> FALSE],
                      k, MaxBytes - len, replaced)
           ok == tmp[k] = f /\ Fits(p, len, k) /\ ~S.panic /\ ~S.miss
       IN /\ sealed' = [sealed EXCEPT ![f] = TRUE]
          /\ panic' = (panic \/ (tmp[k] = f /\ Fits(p, len, k) /\ S.panic))
          /\ miss' = (miss \/ (tmp[k] = f /\ Fits(p, len, k) /\ S.miss))
          /\ younger' = (younger \/ (ok /\ S.younger))
          /\ IF ok
             THEN /\ ent' = [S.ent EXCEPT ![k] = f]
                  /\ tmp' = [tmp EXCEPT ![k] = None]
                  /\ bent' = [bent EXCEPT ![p] = S.bent \cup {k}]
                  /\ used' = [used EXCEPT ![p] = S.used - replaced + len]
                  /\ bsz' = [bsz EXCEPT ![p][k] = len]
                  /\ bmt' = [bmt EXCEPT ![p][k] = Mt(k)]
                  /\ staged' = [staged EXCEPT ![p] = @ - len]
             ELSE /\ ent' = IF tmp[k] = f /\ Fits(p, len, k) THEN S.ent ELSE ent
                  /\ bent' = IF tmp[k] = f /\ Fits(p, len, k) THEN [bent EXCEPT ![p] = S.bent] ELSE bent
                  /\ used' = IF tmp[k] = f /\ Fits(p, len, k) THEN [used EXCEPT ![p] = S.used] ELSE used
                  /\ tmp' = IF tmp[k] = f THEN [tmp EXCEPT ![k] = None] ELSE tmp
                  /\ staged' = IF tmp[k] = f THEN [staged EXCEPT ![p] = @ - len] ELSE staged
                  /\ UNCHANGED <<bsz, bmt>>
    /\ wf' = [wf EXCEPT ![p][k] = None]
    /\ wlen' = [wlen EXCEPT ![p][k] = 0]
    /\ UNCHANGED <<fsize, fkey, damaged, next, lock, bld, rd, crashes, damages, lost>>

\* Drop for Writer after an error or an interrupted prefetch: unlink the
\* temporary file if it is still ours, and only then release its staging.
Drop(p, k) ==
    /\ wf[p][k] # None
    /\ tmp' = IF tmp[k] = wf[p][k] THEN [tmp EXCEPT ![k] = None] ELSE tmp
    /\ staged' = IF tmp[k] = wf[p][k] THEN [staged EXCEPT ![p] = @ - wlen[p][k]] ELSE staged
    /\ wf' = [wf EXCEPT ![p][k] = None]
    /\ wlen' = [wlen EXCEPT ![p][k] = 0]
    /\ UNCHANGED <<ent, fsize, fkey, sealed, damaged, next, lock, bld, bent, bsz, bmt, used, rd,
                   crashes, damages, flags>>

\* The Build drops after its writers: the flock file closes.
End(p) ==
    /\ bld[p]
    /\ \A k \in Keys : wf[p][k] = None
    /\ bld' = [bld EXCEPT ![p] = FALSE]
    /\ lock' = "none"
    /\ UNCHANGED <<disk, build, wf, wlen, rd, crashes, damages, flags>>

\* DiskIndex::load_key opens <key> and checks its length. One reader per
\* process suffices: the readers of one process share no state.
Load(p, k) ==
    /\ rd[p] = None
    /\ ent[k] # None
    /\ fsize[ent[k]] <= MaxBytes
    /\ rd' = [rd EXCEPT ![p] = ent[k]]
    /\ UNCHANGED <<disk, lock, bld, build, wf, wlen, crashes, damages, flags>>

\* The reader checks the header, the footer and every entry, and calls
\* discard on damage: try_lock, then unlink only the same inode.
Read(p) ==
    /\ rd[p] # None
    /\ LET f == rd[p]
           k == fkey[f]
           gone == damaged[f] # "no" /\ lock = "none" /\ ent[k] = f
       IN /\ ent' = IF gone THEN [ent EXCEPT ![k] = None] ELSE ent
          /\ lost' = (lost \/ (gone /\ damaged[ent[k]] = "no"))
    /\ rd' = [rd EXCEPT ![p] = None]
    /\ UNCHANGED <<tmp, fsize, fkey, sealed, damaged, next, lock, bld, build, wf, wlen,
                   crashes, damages, panic, miss, younger>>

\* Storage damages a published entry, in its header or its body.
Damage ==
    /\ damages < MaxDamage
    /\ damages' = damages + 1
    /\ \E k \in Listed, kind \in {"head", "body"} :
        /\ damaged[ent[k]] = "no"
        /\ damaged' = [damaged EXCEPT ![ent[k]] = kind]
    /\ UNCHANGED <<ent, tmp, fsize, fkey, sealed, next, lock, bld, build, wf, wlen, rd,
                   crashes, flags>>

\* A process dies: the kernel drops its flock, its temporary files stay.
Crash(p) ==
    /\ crashes < MaxCrash
    /\ crashes' = crashes + 1
    /\ lock' = IF lock = p THEN "none" ELSE lock
    /\ bld' = [bld EXCEPT ![p] = FALSE]
    /\ wf' = [wf EXCEPT ![p] = [k \in Keys |-> None]]
    /\ wlen' = [wlen EXCEPT ![p] = [k \in Keys |-> 0]]
    /\ rd' = [rd EXCEPT ![p] = None]
    /\ staged' = [staged EXCEPT ![p] = 0]
    /\ UNCHANGED <<disk, bent, bsz, bmt, used, damages, flags>>

Next ==
    \/ Damage
    \/ \E p \in Procs :
        \/ Begin(p) \/ End(p) \/ Crash(p) \/ Read(p)
        \/ \E k \in Keys : Open(p, k) \/ Record(p, k) \/ Publish(p, k) \/ Drop(p, k) \/ Load(p, k)

Spec == Init /\ [][Next]_vars

Symmetry == Permutations(Procs)

TypeOK ==
    /\ ent \in [Keys -> 0..MaxFiles]
    /\ tmp \in [Keys -> 0..MaxFiles]
    /\ lock \in Procs \cup {"none"}
    /\ staged \in [Procs -> 0..MaxBytes]
    /\ used \in [Procs -> 0..(NK * 2)]

\* Only the flock holder has a Build.
LockHeld == \A p \in Procs : bld[p] => lock = p

\* The Budget of a Build is the directory: evict_for never unlinks a missing
\* name, and its expect never fires.
BudgetExact ==
    \A p \in Procs : bld[p] =>
        /\ bent[p] = Listed
        /\ \A k \in bent[p] : bsz[p][k] = fsize[ent[k]]
        /\ used[p] = Sum(bent[p], bsz[p])

NoPanic == ~panic /\ ~miss

\* A published name holds a complete index of its own key, so a reader never
\* sees a partial or foreign index.
EntriesSealed == \A k \in Listed : sealed[ent[k]] /\ fkey[ent[k]] = k

ReadersSound == \A p \in Procs : rd[p] # None => sealed[rd[p]]

\* The published entries fit in max_bytes.
CacheBounded == Sum(Listed, [k \in Keys |-> IF ent[k] # None THEN fsize[ent[k]] ELSE 0]) <= MaxBytes

\* Under the flock every temporary file belongs to a live writer of the
\* holder, so O_EXCL never fails on a leftover.
TmpOwned ==
    \A k \in Keys : tmp[k] # None /\ lock # "none" => wf[lock][k] = tmp[k]

\* Staging is released exactly once per writer.
StagedExact ==
    \A p \in Procs : bld[p] => staged[p] = Sum({k \in Keys : wf[p][k] # None}, wlen[p])

\* Discard removes only a damaged entry.
NoLoss == ~lost

\* Eviction never removes an entry at least as new as the incoming one.
OlderFirst == ~younger
====
