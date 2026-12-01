# Where the design journal lives

Comments in `csrc/` cite a "journal" by section number (for example
`journal §169`) or by file (for example
`journal/lg200/wave-concurrency-20261106.md §58`).  That journal is **not part
of this repository**.  It is the append-only engineering log kept in the
sibling `loonggpu-re` checkout:

```
<workspace>/loonggpu-re/journal/lg200/<file>.md
```

The four entries this tree refers to:

| file | what it answers |
|---|---|
| `abi6-phase1-dynamic-kernarg-20261128.md` | ABI-6 dynamic kernarg base (`s6:s7`) landing in `llc` and `compile_opencl`; why phase-1 ABI-5 images stay byte-identical |
| `kcd-kernel-object-20260927.md` | what the kernel object/descriptor table actually is, where it sits in the R-only segment, and the `rptr=22` / `ring gfx timeout` incident behind the current layout (§106) |
| `lacm-vs-native-20261101.md` | vendor LACm OpenCL vs the cleanroom native path on the same binary and load; the completion-readback finding (§70) |
| `wave-concurrency-20261106.md` | submitting several waves per launch: spin vs wait, completion words and the ring behaviour (§56–§58, §63) |

Conventions:

* `journal §N` — section N of the entry that introduced the surrounding code;
  when the entry matters for a reader the comment names the file, otherwise the
  commit message that added the comment does.
* A bare `journal/...` path is relative to that `loonggpu-re` checkout, not to
  this repository.  The comments state the conclusion inline; the section number
  is provenance for anyone who wants the measurements behind it.
* The journal is written for this workspace and is not shipped in the wheel.
