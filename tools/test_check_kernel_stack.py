"""The qwen4exp kernel-stack scan: an archive whose kernels compiled out is skipped out loud, broken scans stay fatal."""
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "cmake" / "check_kernel_stack.cmake"
CMAKE = shutil.which("cmake")

# Shapes captured from cuobjdump 13.1 -res-usage on a real sm_86 build: an archive whose
# .cu sources compile every kernel out under their BASALT_CUDA_CC guards (prefill_mxfp8 on
# sm_86) still carries an empty fatbin, and cuobjdump parses it without a single function.
KERNELS_USAGE = """
member /build/libkernels.a:attn.cu.o:

Fatbin elf code:
================
arch = sm_86
code version = [1,8]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0
 Function _Z5attnkPf:
  REG:64 STACK:123 SHARED:1024 LOCAL:0 CONSTANT[0]:364 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z8smallkPf:
  REG:8 STACK:64 SHARED:0 LOCAL:0 CONSTANT[0]:364 TEXTURE:0 SURFACE:0 SAMPLER:0

Fatbin ptx code:
================
arch = sm_86
code version = [9,1]
host = linux
compile_size = 64bit
compressed
ptxasOptions = 
"""

EMPTY_FATBIN_USAGE = """
member /build/libprefill_mxfp8.a:moe_mxfp8.cu.o:

Fatbin elf code:
================
arch = sm_86
code version = [1,8]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0

Fatbin ptx code:
================
arch = sm_86
code version = [9,1]
host = linux
compile_size = 64bit
compressed
ptxasOptions = 
"""

FUNCTIONS_NO_STACK_USAGE = KERNELS_USAGE.replace(" STACK:123 ", " ").replace(" STACK:64 ", " ")


def _standin(directory, responses):
    """One cuobjdump stand-in: archive path suffix -> (exit code, stdout text, stderr text)."""
    lines = ['#!/bin/sh', 'if [ "$1" != "-res-usage" ]; then echo "standin: unexpected args $*" >&2; exit 2; fi']
    for suffix, (code, out, err) in responses.items():
        lines.append(f'case "$2" in *{suffix})')
        lines.append(f'  printf \'%s\' {shlex.quote(out)}')
        if err:
            lines.append(f'  printf \'%s\' {shlex.quote(err)} >&2')
        lines.append(f'  exit {code};; esac')
    lines.append('echo "standin: no response for $2" >&2; exit 3')
    path = Path(directory) / "cuobjdump-standin"
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)
    return str(path)


def _run(cuobjdump, inputs, extra=()):
    return subprocess.run(
        [CMAKE, f"-DCUOBJDUMP={cuobjdump}", f"-DINPUTS={';'.join(inputs)}", *extra, "-P", str(SCRIPT)],
        capture_output=True, text=True, timeout=60)


@unittest.skipUnless(CMAKE, "cmake is not installed")
class TestCheckKernelStack(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_an_archive_with_no_device_functions_is_skipped_and_the_rest_sets_the_limit(self):
        # the sm_86 release failure: libprefill_mxfp8.a compiles every kernel out under
        # BASALT_CUDA_CC >= 89, so the scan must skip it out loud and still write the limit
        # from the archives that do carry kernels (red before the fix: FATAL_ERROR on it).
        standin = _standin(self.dir, {
            "libempty.a": (0, EMPTY_FATBIN_USAGE, ""),
            "libkernels.a": (0, KERNELS_USAGE, ""),
        })
        header = self.dir / "stack.hpp"
        run = _run(standin, [str(self.dir / "libempty.a"), str(self.dir / "libkernels.a")],
                   extra=[f"-DOUTPUT={header}"])
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("No device functions in", run.stdout)
        self.assertIn("libempty.a", run.stdout)
        self.assertIn("skipped", run.stdout)
        self.assertIn("kKernelStackLimitBytes = 128;", header.read_text())
        self.assertIn("Largest kernel stack is 123 bytes (limit 128)", run.stdout)

    def test_device_functions_without_a_stack_size_stay_fatal(self):
        # a scan that lost the stack sizes of real kernels is broken output, not an empty archive
        standin = _standin(self.dir, {"libkernels.a": (0, FUNCTIONS_NO_STACK_USAGE, "")})
        run = _run(standin, [str(self.dir / "libkernels.a")])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("No kernel stack sizes in", run.stderr)

    def test_output_without_a_parsed_fatbin_stays_fatal(self):
        # rc 0 with no fatbin parse is the empty/broken-output shape the scan must never accept
        standin = _standin(self.dir, {"libkernels.a": (0, "", "")})
        run = _run(standin, [str(self.dir / "libkernels.a")])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("No kernel stack sizes in", run.stderr)

    def test_every_archive_empty_stays_fatal(self):
        # the limit must come from real kernels: every archive skipped is still a failed scan
        standin = _standin(self.dir, {
            "liba.a": (0, EMPTY_FATBIN_USAGE, ""),
            "libb.a": (0, EMPTY_FATBIN_USAGE, ""),
        })
        run = _run(standin, [str(self.dir / "liba.a"), str(self.dir / "libb.a")])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("No kernel stack sizes in any input", run.stderr)

    def test_a_cuobjdump_failure_stays_fatal(self):
        standin = _standin(self.dir, {"libkernels.a": (1, "", "cuobjdump fatal : Invalid fatbin header\n")})
        run = _run(standin, [str(self.dir / "libkernels.a")])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("cuobjdump failed for", run.stderr)

    def test_header_mode_still_refuses_a_stack_above_the_limit(self):
        header = self.dir / "stack.hpp"
        header.write_text("inline constexpr unsigned kKernelStackLimitBytes = 64;\n")
        standin = _standin(self.dir, {"libkernels.a": (0, KERNELS_USAGE, "")})
        run = _run(standin, [str(self.dir / "libkernels.a")], extra=[f"-DHEADER={header}"])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("above the 64-byte limit", run.stderr)


if __name__ == "__main__":
    unittest.main()