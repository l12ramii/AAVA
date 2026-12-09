"""Pruebas de datos con archivos pequeños sintéticos; no descargan datasets."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from preparar_datos import preparar, indices_validacion, validar_categorias


class DatosTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        q = self.root / 'quickdraw'
        q.mkdir()
        for n, name in enumerate(['house', 'tree', 'umbrella']):
            arr = np.random.default_rng(n).integers(0, 256, (40,784), dtype=np.uint8)
            np.save(q/(name+'.npy'), arr)

    def test_reproducibilidad_disjuncion_formato(self):
        a,b,m = preparar(self.root,'quickdraw',['house','tree'],12,5)
        aa,bb,mm = preparar(self.root,'quickdraw',['house','tree'],12,5)
        torch.testing.assert_close(a,aa,rtol=0,atol=0)
        torch.testing.assert_close(b,bb,rtol=0,atol=0)
        self.assertEqual(m,mm)
        self.assertEqual(a.shape,(24,1,28,28))
        self.assertEqual(b.shape,(10,1,28,28))
        self.assertEqual(a.dtype,torch.float32)
        self.assertGreaterEqual(a.min().item(),-1)
        self.assertLessEqual(a.max().item(),1)
        ids=lambda records:{(r['categoria'],r['indice']) for r in records}
        self.assertFalse(ids(m['train_indices']) & ids(m['val_indices']))
        self.assertEqual(indices_validacion(m).tolist(),list(range(10)))

    def test_una_categoria_y_orden(self):
        _,_,m = preparar(self.root,'quickdraw',['house'],10,2)
        _,_,n = preparar(self.root,'quickdraw',['tree','house'],10,2)
        self.assertEqual(m['train_indices'],n['train_indices'][10:])
        self.assertEqual(indices_validacion(m).tolist(),[0,1])

    def test_cache_alterada(self):
        preparar(self.root,'quickdraw',['house'],10,2)
        p=self.root/'quickdraw/house.npy'
        arr=np.load(p); arr[0,0] ^= 1; np.save(p,arr)
        with self.assertRaisesRegex(ValueError,'alterado'):
            preparar(self.root,'quickdraw',['house'],10,2)

    def test_parametros_invalidos(self):
        for cats in [[],['house','house'],['../house'],['house/tree']]:
            with self.assertRaises(ValueError): validar_categorias(cats)
        with self.assertRaises(ValueError): preparar(self.root,'quickdraw',['house'],40,1)
        with self.assertRaises(ValueError): preparar(self.root,'quickdraw',['house'],0,1)
        with self.assertRaises(ValueError): preparar(self.root,'desconocido')

    def test_fashion_legacy(self):
        m={'val_indices':list(range(1000))}
        self.assertEqual(indices_validacion(m).tolist(),[100*c+j for c in range(10) for j in range(10)])

    def test_evaluacion_rechaza_pesos_otro_dataset(self):
        from experimento import comparar
        fake={'config':{'T':100},'manifest_sha256':'otro', 'datos_config':{'dataset':'quickdraw','categorias':['house'],'train_por_clase':10,'val_por_clase':2}}
        with patch('experimento.cargar',return_value=(None,None,fake)):
            with self.assertRaisesRegex(ValueError,'no corresponden'):
                comparar(pesos=self.root,salida=self.root/'salida',datos=self.root)
        self.assertFalse((self.root/'salida').exists())


if __name__=='__main__': unittest.main()
