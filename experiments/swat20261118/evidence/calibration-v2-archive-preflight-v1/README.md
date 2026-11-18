# V2 archive consumer preflight

Five local synthetic metadata fixtures passed. This tests the independent archive only: no real package result, score array, weight, model or queue was accessed. All 13 live-controller source hashes remain unchanged; the three v2 training source files are byte-identical to their frozen f30ad35 commit. The actual completed-package archive will run only after final native, outer-job and controller acceptance.

New lineage metadata copies preserve original bytes. Bulk/state remains remote, with recorded SHA/size/path. Source identity and the test command are in `checks.json`.
