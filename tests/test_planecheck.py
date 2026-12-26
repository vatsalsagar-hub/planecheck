import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from planecheck import GeometryError, estimate, project, robust_fit, warp, size

ROOT = Path(__file__).resolve().parents[1]


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.source = np.array([(x, y) for y in (0, 60, 120)
                                for x in (0, 80, 160, 240)], dtype=float)
        self.h = np.array([[1.1, .12, 15], [.05, .9, 20], [.0002, -.0001, 1]])
        # Independent analytic projection, not the function being tested.
        self.target = np.array([[(1.1*x+.12*y+15)/(1+.0002*x-.0001*y),
                                 (.05*x+.9*y+20)/(1+.0002*x-.0001*y)]
                                for x, y in self.source])

    def test_exact_coordinates_and_unseen_points(self):
        fit = estimate(self.source, self.target)
        p = np.array([[35., 44.]])
        den = 1+.0002*35-.0001*44
        truth = np.array([[(1.1*35+.12*44+15)/den, (.05*35+.9*44+20)/den]])
        np.testing.assert_allclose(project(fit,p), truth, atol=1e-8)

    def test_invariants_robust_outliers(self):
        q = self.target.copy()
        q[[2, 7]] += (80,-70)
        f = robust_fit(self.source,q,threshold=.5)
        f2 = robust_fit(self.source,q,threshold=.5)
        self.assertEqual(np.flatnonzero(~f.inliers).tolist(), [2,7])
        np.testing.assert_array_equal(f.inliers, f.errors<=.5)
        np.testing.assert_allclose(f.matrix,f2.matrix)
        np.testing.assert_allclose(project(f.matrix,self.source),self.target,atol=1e-7)

    def test_large_coordinate_origin(self):
        s = self.source + 1_000_000
        d = self.target + 2_000_000
        f = estimate(s,d)
        np.testing.assert_allclose(project(f,s),d,atol=2e-5)

    def test_collinear_and_duplicate_rejected(self):
        p = np.column_stack((np.arange(8),np.arange(8)))
        with self.assertRaises(GeometryError):
            robust_fit(p,p)
        q = self.source.copy()
        q[1] = q[0]
        with self.assertRaises(GeometryError):
            robust_fit(q,self.target)

    def test_no_consensus(self):
        q = np.random.default_rng(1).uniform(0,500,self.source.shape)
        with self.assertRaises(GeometryError):
            robust_fit(self.source,q,threshold=.0001)

    def test_warp_identity_and_translation(self):
        a = np.arange(60,dtype=np.uint8).reshape(4,5,3)
        im = Image.fromarray(a)
        identity = np.asarray(warp(im,np.eye(3),(5,4)))
        np.testing.assert_array_equal(identity[:,:,:3],a)
        self.assertTrue((identity[:,:,3]==255).all())
        trans = np.array([[1,0,1],[0,1,0],[0,0,1]])
        p = np.asarray(warp(im,trans,(5,4)))
        self.assertTrue((p[:,0,3]==0).all())
        np.testing.assert_array_equal(p[:,1:,:3],a[:,:-1,:])

    def test_bilinear_half_pixel(self):
        a=np.array([[[0,0,0],[100,100,100]],[[200,200,200],[240,240,240]]],dtype=np.uint8)
        h=np.array([[1,0,-.5],[0,1,-.5],[0,0,1.]])
        p=np.asarray(warp(Image.fromarray(a),h,(2,2)))
        np.testing.assert_array_equal(p[0,0],[135,135,135,255])
        self.assertEqual(p[1,1,3],0)

    def test_horizon_rejected(self):
        h=np.linalg.inv(np.array([[1,0,0],[0,1,0],[.5,0,-1]]))
        with self.assertRaises(GeometryError):
            warp(Image.new("RGB",(6,6)),h,(6,6))

    def test_size_limit(self):
        with self.assertRaises(GeometryError):
            size([100000,100000])


class CliTests(unittest.TestCase):
    def invoke(self,*args):
        return subprocess.run([sys.executable,str(ROOT/"planecheck.py"),*map(str,args)],
                              capture_output=True,text=True)

    def test_demo_outputs_and_reproducible_register(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"demo"
            r=self.invoke("demo",base)
            self.assertEqual(r.returncode,0,r.stderr)
            data=json.loads(r.stdout)
            self.assertEqual(data["outliers"],[3,10,14])
            self.assertLess(data["inlier_rms_target_px"],1)
            self.assertGreater(data["coverage_fraction"],.95)
            with Image.open(base/"result"/"registered.png") as im:
                self.assertEqual(im.size,(640,480))
                rectified = np.asarray(im).astype(float)
            with Image.open(base/"reference.png") as im:
                reference = np.asarray(im).astype(float)
            covered = rectified[:,:,3] == 255
            self.assertLess(np.mean(np.abs(reference[covered]-rectified[:,:,:3][covered])),5)
            r2=self.invoke("register",base/"photo.png",base/"matches.json",Path(tmp)/"again")
            self.assertEqual(r2.returncode,0,r2.stderr)
            self.assertEqual(json.loads(r2.stdout),data)
            self.assertEqual((base/"result"/"registered.png").read_bytes(),
                             (Path(tmp)/"again"/"registered.png").read_bytes())
            # Existing output is never overwritten.
            self.assertEqual(self.invoke("register",base/"photo.png",base/"matches.json",Path(tmp)/"again").returncode,2)

    def test_invalid_inputs_do_not_publish_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); f=root/"bad.json"
            f.write_text(json.dumps({"source_size":[10,10],"target_size":[10,10],
                                     "source":[[True,2]]*6,"target":[[1,2]]*6}))
            im=root/"photo.png"; Image.new("RGB",(10,10)).save(im)
            r=self.invoke("register",im,f,root/"result")
            self.assertEqual(r.returncode,2)
            self.assertFalse((root/"result").exists())


if __name__ == "__main__":
    unittest.main()
