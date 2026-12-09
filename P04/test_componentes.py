"""Pruebas pequeñas con resultados calculables a mano: python -m unittest -v."""
# MJMJ/2026

import unittest
import numpy as np
from componentes import mascara_movimiento, construir_mei, construir_mhi, representar, evaluar
from soporte import descriptor


class ComponentesTest(unittest.TestCase):
    def test_t1_signo_y_umbral_estricto(self):
        f = np.array([[[250, 0, 20]], [[0, 250, 35]]], dtype=np.uint8)
        np.testing.assert_array_equal(mascara_movimiento(f, 15), [[[True, True, False]]])
        self.assertEqual(mascara_movimiento(f).dtype, np.bool_)

    def test_t1_estatico(self):
        self.assertFalse(mascara_movimiento(np.ones((3, 2, 2), dtype=np.uint8)).any())

    def test_t2_union_no_suma(self):
        d = np.array([[[1, 0, 0]], [[1, 1, 0]]], dtype=bool)
        np.testing.assert_array_equal(construir_mei(d), [[1, 1, 0]])
        self.assertEqual(construir_mei(d).dtype, np.float32)

    def test_t3_recencia_y_olvido(self):
        d = np.array([[[1, 0, 0]], [[0, 1, 0]], [[0, 0, 1]]], dtype=bool)
        np.testing.assert_allclose(construir_mhi(d, 3), [[1/3, 2/3, 1]])
        np.testing.assert_allclose(construir_mhi(d, 2), [[0, .5, 1]])
        np.testing.assert_allclose(construir_mhi(d, 1), [[0, 0, 1]])

    def test_t3_reactivacion(self):
        d = np.array([[[1]], [[0]], [[1]]], dtype=bool)
        np.testing.assert_array_equal(construir_mhi(d, 2), [[1]])
        np.testing.assert_array_equal(construir_mhi(np.zeros_like(d), 2), [[0]])

    def test_t4_soporte_comun(self):
        f = np.array([[[0, 0, 0]], [[100, 0, 0]], [[100, 100, 0]]], dtype=np.uint8)
        def spy(p, s):
            np.testing.assert_array_equal(s, [[True, True, False]])
            return np.zeros(1024, dtype=np.float32)
        x, p = representar(f, 'MHI', 15, 1, spy)
        self.assertEqual(x.shape, (1024,))
        np.testing.assert_array_equal(p, [[0, 1, 0]])

    def test_t4_cero_y_norma(self):
        x, _ = representar(np.zeros((3, 2, 2), dtype=np.uint8), 'MEI', 15, 2, descriptor)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(float(np.linalg.norm(x)), 0)
        self.assertAlmostEqual(float(np.linalg.norm(descriptor(np.ones((2, 3)), np.ones((2, 3), bool)))), 1, places=6)

    def test_t5_orientacion_y_desbalance(self):
        m = evaluar([0, 0, 0, 1], [0, 0, 1, 1], 3)
        self.assertEqual(m['confusion'], [[2, 1, 0], [0, 1, 0], [0, 0, 0]])
        self.assertEqual(m['accuracy'], .75)
        self.assertAlmostEqual(m['balanced_accuracy'], 5/6)
        self.assertIsNone(m['recall_por_clase'][2])

    def test_t5_vacio(self):
        m = evaluar([], [], 2)
        self.assertIsNone(m['accuracy'])
        self.assertIsNone(m['balanced_accuracy'])

    def test_inversion(self):
        f = np.array([[[0, 0]], [[50, 0]], [[50, 50]]], dtype=np.uint8)
        d, dr = mascara_movimiento(f), mascara_movimiento(f[::-1])
        np.testing.assert_array_equal(construir_mei(d), construir_mei(dr))
        self.assertFalse(np.array_equal(construir_mhi(d, 2), construir_mhi(dr, 2)))


if __name__ == '__main__':
    unittest.main()
