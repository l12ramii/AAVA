"""Pruebas pequeñas; la plantilla debe fallar hasta completar T1-T5."""
import unittest
from unittest.mock import patch
import torch
from torch import nn
import componentes as c


class Cero(nn.Module):
    def forward(self, x, t):
        return torch.zeros_like(x)


class Pruebas(unittest.TestCase):
    def setUp(self):
        # Calendario independiente de T1 para aislar las tareas.
        self.s = {'beta': torch.tensor([0.1, 0.2]), 'alpha': torch.tensor([0.9, 0.8]),
                  'alpha_bar': torch.tensor([0.9, 0.72])}

    def test_T1_calendario(self):
        s = c.calendario(2, 0.1, 0.2)
        for k in self.s:
            torch.testing.assert_close(s[k], self.s[k])
        self.assertEqual(s['beta'].dtype, torch.float32)
        with self.assertRaises(ValueError):
            c.calendario(1)

    def test_T2_ruido_y_broadcast(self):
        x = torch.ones(2, 1, 3, 3)
        t = torch.tensor([0, 1])
        y = c.q_sample(x, t, torch.zeros_like(x), self.s)
        torch.testing.assert_close(y[:, 0, 0, 0], torch.tensor([0.9, 0.72]).sqrt())
        z = c.q_sample(torch.zeros_like(x), t, x, self.s)
        torch.testing.assert_close(z[:, 0, 0, 0], torch.tensor([0.1, 0.28]).sqrt())
        self.assertEqual(y.shape, x.shape)

    def test_T3_objetivo_gradiente(self):
        class Constante(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor(0.0))
            def forward(self, x, t):
                return torch.zeros_like(x) + self.w
        m = Constante()
        x = torch.zeros(2, 1, 3, 3)
        loss = c.training_loss(m, x, torch.tensor([0, 1]), torch.ones_like(x), self.s)
        self.assertEqual(loss.ndim, 0)
        self.assertAlmostEqual(loss.item(), 1.0)
        loss.backward()
        self.assertAlmostEqual(m.w.grad.item(), -2.0, places=5)

    def test_T4_ultimo_paso_sin_ruido(self):
        x = torch.ones(2, 1, 3, 3)
        y = c.p_sample(Cero(), x, torch.tensor([0, 1]), x, self.s)
        expected = torch.tensor([1 / 0.9**0.5, 1 / 0.8**0.5 + 0.2**0.5])
        torch.testing.assert_close(y[:, 0, 0, 0], expected)

    def test_T4_prediccion_no_nula(self):
        class Uno(nn.Module):
            def forward(self, x, t):
                return torch.ones_like(x)
        y = c.p_sample(Uno(), torch.zeros(1, 1, 2, 2), torch.tensor([1]), torch.zeros(1, 1, 2, 2), self.s)
        self.assertAlmostEqual(y[0, 0, 0, 0].item(), -0.2 / (0.28 * 0.8)**0.5, places=5)

    def test_T5_orden_semilla_y_sin_gradientes(self):
        seen = []
        def paso(modelo, x, t, ruido, schedule):
            seen.append(t[0].item())
            self.assertFalse(torch.is_grad_enabled())
            return x + ruido * 0.01
        with patch.object(c, 'p_sample', side_effect=paso):
            m = Cero().train()
            a, trace = c.generar(m, self.s, 2, 7)
            self.assertEqual(seen, [1, 0])
            self.assertFalse(m.training)
            b, _ = c.generar(m, self.s, 2, 7)
            d, _ = c.generar(m, self.s, 2, 8)
        torch.testing.assert_close(a, b)
        self.assertFalse(torch.equal(a, d))
        self.assertEqual(a.shape, (2, 1, 28, 28))
        self.assertIn(2, trace)
        self.assertIn(0, trace)
        inicial = torch.randn(2, 1, 28, 28, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(trace[2], inicial)
        torch.testing.assert_close(a, trace[0])


if __name__ == '__main__':
    unittest.main()
