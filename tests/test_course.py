import json
import re
import os
import subprocess
import sys
import unittest

import numpy as np

from lab.build import ROOT, source
from lab.reference import make_case, reference
from lab.check import compare, PAD, SENTINEL
from leetcann import select

OPS = json.loads((ROOT / "catalog.json").read_text(encoding="utf8"))


class CourseTests(unittest.TestCase):
    def test_named_entries(self):
        self.assertEqual([op["id"] for op in OPS],list(range(1,53)))
        names = set()
        for op in OPS:
            path = source(op)
            text = path.read_text(encoding="utf8")
            self.assertTrue(path.with_name("README.md").is_file())
            found = re.findall(r"__global__ __(?:cube|vector)__ void (lc\d+_v\d+)\(", text)
            self.assertEqual(found, [f"lc{op['id']:03}_v{i}" for i in range(1,5)])
            for name in found:
                self.assertIn("LC_CALL("+name+",", text)
                names.add(name)
        self.assertEqual(len(names),208)

    def test_filter(self):
        self.assertEqual([op["id"] for op in select(OPS,"003-005,7,rms_norm")],[3,4,5,7])
        for bad in ("xyz","0","54","3-2"):
            with self.assertRaises(ValueError):
                select(OPS,bad)

    def test_list_in_legacy_windows_pipe(self):
        env = dict(os.environ, PYTHONIOENCODING="gbk:strict")
        output = subprocess.check_output(
            [sys.executable, "leetcann.py", "list"], cwd=ROOT, env=env)
        lines = output.decode("utf-8").splitlines()
        self.assertEqual(len(lines), len(OPS))
        for op,line in zip(OPS,lines):
            self.assertIn(op["formula"],line)

    def test_bad_input_before_device_import(self):
        for args, message in [
            (["check", "011", "--shape", "2x32x32x64"], "batch=1"),
            (["check", "001", "--shape", "1x1025"], "1..1024"),
            (["check", "002", "--shape", ""], "invalid dimension"),
            (["check", "1-999999999"], "unknown exercise ID"),
        ]:
            proc = subprocess.run(
                [sys.executable, "-S", "leetcann.py", *args, "--target", "npu"],
                cwd=ROOT, capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn(message.encode(),proc.stderr)
            self.assertNotIn(b"Traceback",proc.stderr)

    def test_large_activation_inputs(self):
        a = np.array([[-2000., 0., 2000.]])
        with np.errstate(over="raise", invalid="raise"):
            for i in (17,18,19,20,21,22,24,25):
                self.assertTrue(np.all(np.isfinite(reference(i,[a]))),i)
            np.testing.assert_allclose(reference(22,[a]),[[0.,np.log(2.),2000.]])
            np.testing.assert_allclose(reference(17,[a]),[[0.,.5,1.]])
            np.testing.assert_allclose(reference(20,[a]),[[-2.,0.,2000.]])

    def test_reject_unsupported_shapes(self):
        for i,shape in [(1,(1,1,0,1025)), (11,(2,32,32,64)), (12,(2,32,16,64)),
                        (12,(2,32,32,96)), (10,(1,0,0,128))]:
            with self.assertRaises(ValueError):
                make_case(OPS[i-1],shape)

    def test_broadcast_and_residual(self):
        a = np.array([[1.,3.],[2.,4.]])
        b = np.array([[0.,0.],[1.,1.]])
        c = np.array([2.,3.])
        y,h,rstd = reference(8,[a,b,c])
        np.testing.assert_allclose(h,a+b)
        np.testing.assert_allclose(y,reference(7,[a+b,c])[0])
        np.testing.assert_allclose(rstd,1/np.sqrt([[5.000001],[17.000001]]))

    def test_backward_formulas(self):
        x = np.array([[-1.6,0.2,0.8,1.1]])
        g = np.array([[0.1,-0.1,0.7,0.3]])
        delta = 1e-5
        for front,back in [(17,27),(18,28),(46,47)]:
            y = reference(front,[x])
            deriv = reference(back,[x if front==18 else y,g])
            numerical = []
            for j in range(x.size):
                eps = np.zeros_like(x)
                eps[0,j] = delta
                numerical.append(np.sum((reference(front,[x+eps])-reference(front,[x-eps]))*g)/(2*delta))
            np.testing.assert_allclose(deriv[0],numerical,atol=1e-8)

    def test_quant_ties_and_zero(self):
        q,s = reference(10,[np.array([[-127.,0.5,1.5,-1.5],[0.,0.,0.,0.]])])
        np.testing.assert_array_equal(q,[[-127,0,2,-2],[0,0,0,0]])
        np.testing.assert_array_equal(s,[[1.],[1.]])

    def test_gather_pack(self):
        c = make_case(OPS[5],(1,2,0,7))
        np.testing.assert_array_equal(c.packed[14:].view(np.uint32)//4,c.values[1].ravel())
        np.testing.assert_array_equal(c.gold[0][0],c.values[0][0,::-1])

    def test_sentinels(self):
        op = OPS[0]
        case = make_case(op,(1,1,0,7))
        buf = np.full(case.words+2*PAD,SENTINEL,np.float32)
        buf[PAD:-PAD] = case.gold[0].ravel()
        compare(op,case,buf)
        for i in (PAD-1,-PAD):
            changed = buf.copy()
            changed[i] = 0
            with self.assertRaises(AssertionError):
                compare(op,case,changed)


if __name__=="__main__":
    unittest.main()
