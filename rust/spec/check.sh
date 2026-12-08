#!/bin/sh
# Usage: check.sh [--all | --mutants | --traces | --apalache]
#   (none)     model-check FuseKernel.cfg, LiveRefresh.cfg, Activity.cfg and
#              DiskIndex.cfg
#   --all      also FuseKernelShared.cfg (two directory handles) and
#              LiveRefreshDeep.cfg (three environment steps)
#   --mutants  check that every planted spec defect breaks its property
#   --traces   replay the runs of the Rust conformance test in TraceFuse
#   --apalache check with TLC that FuseKernel refines FuseApa, then prove
#              with Apalache that IndInv is inductive for FuseApa (N = 3),
#              then check that two planted defects break those checks
set -eu

version=v1.7.4
sha256=936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88
cache=${XDG_CACHE_HOME:-$HOME/.cache}/tlaplus/$version
jar=$cache/tla2tools.jar
spec=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
apalache_version=0.63.0
apalache_sha256=a756e96af249bf33cd7629667a49472cb26ac8227c48583da139b414834d59df
apalache_cache=${XDG_CACHE_HOME:-$HOME/.cache}/apalache/v$apalache_version
apalache=$apalache_cache/apalache-$apalache_version/bin/apalache-mc
library=

fetch() {
	if [ -f "$jar" ] && echo "$sha256  $jar" | sha256sum -c --status; then
		return
	fi
	mkdir -p "$cache"
	curl -sSLf -o "$jar.part" "https://github.com/tlaplus/tlaplus/releases/download/$version/tla2tools.jar"
	if ! echo "$sha256  $jar.part" | sha256sum -c --status; then
		rm -f "$jar.part"
		echo "tla2tools.jar $version does not match sha256 $sha256" >&2
		exit 1
	fi
	mv "$jar.part" "$jar"
}

fetch_apalache() {
	tgz=$apalache_cache/apalache-$apalache_version.tgz
	if ! { [ -f "$tgz" ] && echo "$apalache_sha256  $tgz" | sha256sum -c --status; }; then
		mkdir -p "$apalache_cache"
		curl -sSLf -o "$tgz.part" \
			"https://github.com/apalache-mc/apalache/releases/download/v$apalache_version/apalache-$apalache_version.tgz"
		if ! echo "$apalache_sha256  $tgz.part" | sha256sum -c --status; then
			rm -f "$tgz.part"
			echo "apalache $apalache_version does not match sha256 $apalache_sha256" >&2
			exit 1
		fi
		mv "$tgz.part" "$tgz"
		rm -rf "${apalache_cache:?}/apalache-$apalache_version" "${apalache_cache:?}/std"
	fi
	if [ ! -x "$apalache" ]; then
		tar xzf "$tgz" -C "$apalache_cache"
	fi
	if [ ! -f "$apalache_cache/std/Apalache.tla" ]; then
		mkdir -p "$apalache_cache/std"
		unzip -p "$apalache_cache/apalache-$apalache_version/lib/apalache.jar" \
			tla2sany/StandardModules/Apalache.tla >"$apalache_cache/std/Apalache.tla"
	fi
	library=$apalache_cache/std
}

module() {
	case $(basename "$1" .cfg) in
	FuseKernel*) echo FuseKernel.tla ;;
	LiveRefresh*) echo LiveRefresh.tla ;;
	*) basename "$1" .cfg | sed 's/$/.tla/' ;;
	esac
}

tlc() {
	(CDPATH='' cd -- "$1" && java -XX:+UseParallelGC -Xmx10g -Djava.io.tmpdir="$work" \
		${library:+"-DTLA-Library=$library"} -cp "$jar" \
		tlc2.TLC -workers auto -metadir "$work/states-$(basename "$1")-$(basename "$2" .cfg)" \
		-config "$2" "$(module "$2")")
}

failed=0

config=FuseKernel.cfg

mutant() {
	dir=$work/$1
	mkdir -p "$dir"
	cp "$spec"/*.tla "$dir"/
	sed -i "$4" "$dir/$2"
	if [ "$3" = Liveness ]; then
		want="^Error: Temporal properties were violated"
	elif [ "$3" = Refines ]; then
		want="^Error: Action property Refines is violated"
	else
		want="^Error: Invariant $3 is violated"
	fi
	if cmp -s "$dir/$2" "$spec/$2"; then
		echo "mutant $1: edit did not apply" >&2
		failed=1
	elif tlc "$dir" "$spec/$config" >"$dir/log" 2>&1; then
		echo "mutant $1: survived" >&2
		failed=1
	elif grep -q "$want" "$dir/log"; then
		echo "mutant $1: killed by $3"
	else
		echo "mutant $1: failed without breaking $3" >&2
		grep -m1 "^Error" "$dir/log" >&2 || true
		failed=1
	fi
}

mutants() {
	mutant no-child-hold FuseInodes.tla HoldsMatch \
		's/<<Each(HoldEntry, U, L.kids), L.kids>>/<<U, L.kids>>/'
	mutant replace-ignores-handles FuseInodes.tla HoldsMatch \
		's/ELSE IF Refs(U, L) > 0 THEN <<Each/ELSE IF FALSE THEN <<Each/'
	mutant collect-ignores-holds FuseInodes.tla SnapshotsCurrent \
		's|n.lookups # 0 \\/ n.holds # 0|n.lookups # 0|'
	mutant collect-ignores-lookups FuseInodes.tla KernelRefsCurrent \
		's|n.link = "A" \\/ n.lookups # 0 \\/|n.link = "A" \\/|'
	mutant releasedir-always-releases FuseInodes.tla NoPanic \
		's|D.list # NoList /\\ Refs(U, D.list) = 0|D.list # NoList|'
	mutant opendir-no-hold FuseInodes.tla SharedListingHeld \
		's/Hold(\[T EXCEPT !.dirs\[h\] = \(.*\)\], d)$/[T EXCEPT !.dirs[h] = \1]/'
	mutant reclaim-no-decrement FuseInodes.tla ChildCounts \
		's/!.node\[p\].children = @ - 1\]/!.node[p].children = @]/'
	mutant reclaim-with-children FuseInodes.tla ParentsLive \
		's/ELSE IF P.node\[s\].children = 0 THEN Reclaim/ELSE IF TRUE THEN Reclaim/'
	mutant remove-keeps-entry FuseInodes.tla ListingsCurrent \
		's/SetList(R\[1\], p, R\[2\] \\ {e})/SetList(R[1], p, R[2])/'
	mutant forget-no-collect FuseInodes.tla NoLeak \
		's/IN Collect(\(\[T EXCEPT !.node\[s\].lookups = .*\]\), s)$/IN \1/'
	mutant readdirplus-no-lookup FuseKernel.tla LookupsCover \
		"s/t' = Lookup(T, s)/t' = T/"
	mutant lookup-unbounded FuseKernel.tla TypeOK \
		's/kref\[s\].n + reply\[s\].n < MaxRef/TRUE/'

	config=LiveRefresh.cfg
	mutant publish-ignores-arc LiveRefresh.tla CleanIsFresh \
		's/IF ~Valid(t, th) \\\/ t.arc\[x\] # ta\[th\]/IF ~Valid(t, th)/'
	mutant no-owner-lock LiveRefresh.tla OwnerExclusive \
		's/~\\E o \\in Threads \\ {th} : pc\[o\] \\in Holding \/\\ tg\[o\] = tg\[th\]/TRUE/'
	mutant none-without-index LiveRefresh.tla CleanIsFresh \
		's/(IF ti\[th\] = td\[th\] THEN {\[k |-> "none"\]} ELSE {})/{[k |-> "none"]}/'
	mutant take-keeps-index LiveRefresh.tla IndexTakenOnce \
		"s/t' = \[T2 EXCEPT !.idx\[x\] = NoIdx\]/t' = T2/"
	mutant err-cleans LiveRefresh.tla CleanIsFresh \
		's/tr\[th\].k = "err" -> \[t EXCEPT !.idx\[x\] = ti\[th\]\]/tr[th].k = "err" -> [t EXCEPT !.idx[x] = ti[th], !.dirty[x] = FALSE]/'
	mutant remove-only-self LiveRefresh.tla TreeShape \
		's/^Remove(T, y) == Gone(T, Below(y))/Remove(T, y) == Gone(T, {y})/'
	mutant retry-keeps-index LiveRefresh.tla IndexIsPublished \
		"s/            \/\\\\ UNCHANGED <<t, local>>/            \/\\\\ t' = [t EXCEPT !.idx[x] = IF tr[th].k = \"dir\" \/\\\\ Valid(t, th) THEN tr[th].v ELSE @] \/\\\\ UNCHANGED local/"
	mutant retry-forever LiveRefresh.tla Liveness \
		's/IF ~Valid(t, th) \\\/ t.arc\[x\] # ta\[th\]$/& \\\/ td[th] # 0/'

	config=Activity.cfg
	mutant leave-no-notify Activity.tla Liveness \
		"s/waiting' = IF fg - 1 = 0 THEN {} ELSE waiting/waiting' = waiting/"

	config=DiskIndex.cfg
	mutant discard-ignores-identity DiskIndex.tla NoLoss \
		's|lock = "none" /\\ ent\[k\] = f$|lock = "none" /\\ ent[k] # None|'
	mutant discard-ignores-lock DiskIndex.tla BudgetExact \
		's|# "no" /\\ lock = "none" /\\ ent|# "no" /\\ ent|'
	mutant scan-keeps-tmp DiskIndex.tla TmpOwned \
		's,^    /\\ tmp. = \[k \\in Keys |-> None\]$,    /\\ UNCHANGED tmp,'
	mutant fits-ignores-newer DiskIndex.tla OlderFirst \
		's|Sum({e \\in bent\[p\] : e # k /\\ bmt\[p\]\[e\] >= Mt(k)}, bsz\[p\]) + pending|pending|'
	mutant evict-newest-first DiskIndex.tla OlderFirst \
		's|bmt\[p\]\[e\] <= bmt\[p\]\[o\]|bmt[p][e] >= bmt[p][o]|'
	mutant add-keeps-replaced DiskIndex.tla BudgetExact \
		's|S.used - replaced + len\]|S.used + len]|'
	mutant drop-skips-unlink DiskIndex.tla TmpOwned \
		's|IF tmp\[k\] = wf\[p\]\[k\] THEN \[tmp EXCEPT !\[k\] = None\] ELSE tmp|tmp|'
}

replay() {
	cp "$spec"/FuseInodes.tla "$spec"/FuseKernel.tla "$spec"/TraceFuse.tla "$spec"/TraceFuse.cfg "$1"/
	n=$(grep -c '^\[op' "$1/TraceData.tla")
	(CDPATH='' cd -- "$1" && java -XX:+UseParallelGC -Xmx2g -cp "$jar" tlc2.TLC -workers 1 \
		-metadir "$1/states" -dump "$1/dump" -config TraceFuse.cfg TraceFuse.tla >"$1/log" 2>&1) || true
	k=$(grep -oE '^/\\ i = [0-9]+' "$1/dump.dump" | grep -oE '[0-9]+' | sort -n | tail -1)
	rm -rf "$1/states" "$1/dump.dump"
	if grep -q "^Error: Invariant Unfinished is violated" "$1/log" && [ "$k" = $((n + 1)) ]; then
		echo "trace $(basename "$1"): accepted $n events"
	else
		echo "trace $(basename "$1"): rejected at event $k of $n" >&2
		grep '^\[op' "$1/TraceData.tla" | sed -n "${k}p" | cut -c1-100 >&2
		grep -m1 "^Error" "$1/log" >&2 || true
		return 1
	fi
}

model() {
	cp "$spec"/FuseApa.tla "$1"/
	cat >"$1/MC.tla" <<'EOF'
---- MODULE MC ----
EXTENDS Integers
VARIABLES
    \* @type: $tree;
    t,
    \* @type: $refs;
    kref,
    \* @type: $refs;
    reply,
    \* @type: $refs;
    kopen
INSTANCE FuseApa WITH N <- 3, H <- 2
====
EOF
}

prove() {
	(CDPATH='' cd -- "$1" && "$apalache" check --out-dir="$1/out" \
		--init="$2" --inv=IndInv --length="$3" MC.tla) >"$1/$2.log" 2>&1
}

obligation() {
	if prove "$1" "$2" "$3"; then
		echo "apalache: $4 holds"
	else
		echo "apalache: $4 fails" >&2
		grep -E "violat|EXITCODE" "$1/$2.log" >&2 || tail -20 "$1/$2.log" >&2
		failed=1
	fi
}

inductive() {
	config=FuseApaRefine.cfg
	echo "== $config"
	if ! tlc "$spec" "$spec/$config" >"$work/log" 2>&1; then
		failed=1
	fi
	grep -E "^Error|No error has been found|distinct states found" "$work/log" || tail -20 "$work/log"
	dir=$work/apalache
	mkdir -p "$dir"
	model "$dir"
	obligation "$dir" Init 0 "Init => IndInv"
	obligation "$dir" IndInit 1 "IndInv /\\ Next => IndInv'"
	mutant collect-ignores-live-kids FuseApa.tla Refines \
		's/ \/\\ LiveKids(U, x) \\subseteq F}/}/'
	dir=$work/inv-drops-lookups
	mkdir -p "$dir"
	model "$dir"
	sed -i '/^    \/\\ LookupsMatch$/d' "$dir/FuseApa.tla"
	if cmp -s "$dir/FuseApa.tla" "$spec/FuseApa.tla"; then
		echo "mutant inv-drops-lookups: edit did not apply" >&2
		failed=1
	elif prove "$dir" IndInit 1; then
		echo "mutant inv-drops-lookups: survived" >&2
		failed=1
	elif grep -q "EXITCODE: ERROR (12)" "$dir/IndInit.log"; then
		echo "mutant inv-drops-lookups: killed by consecution"
	else
		echo "mutant inv-drops-lookups: failed without a counterexample" >&2
		tail -5 "$dir/IndInit.log" >&2
		failed=1
	fi
}

case ${1:-} in
"") configs="FuseKernel.cfg LiveRefresh.cfg Activity.cfg DiskIndex.cfg" ;;
--apalache) configs=apalache ;;
--all) configs="FuseKernel.cfg FuseKernelShared.cfg LiveRefresh.cfg LiveRefreshDeep.cfg Activity.cfg DiskIndex.cfg" ;;
--mutants) configs= ;;
--traces) configs=traces ;;
--replay)
	fetch
	replay "$2"
	exit
	;;
*)
	echo "usage: $0 [--all | --mutants | --traces | --apalache]" >&2
	exit 2
	;;
esac

fetch
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ -z "$configs" ]; then
	mutants
elif [ "$configs" = apalache ]; then
	configs=
	fetch_apalache
	inductive
elif [ "$configs" = traces ]; then
	configs=
	(CDPATH='' cd -- "$spec/.." && TBOARDFS_TRACE="$work/traces" \
		cargo test --quiet tree_keeps_fuse_kernel_invariants) || failed=1
	find "$work/traces" -maxdepth 1 -name 'seed-*' -print0 |
		xargs -0 -r -P 4 -n 1 sh "$0" --replay || failed=1
fi
for config in $configs; do
	echo "== $config"
	if ! tlc "$spec" "$spec/$config" >"$work/log" 2>&1; then
		failed=1
	fi
	grep -E "^Error|No error has been found|distinct states found|depth of the complete" "$work/log" || tail -20 "$work/log"
done
exit "$failed"
