"""Cinco tareas DDPM. t es un índice Python: 0,...,T-1 (tiempo matemático t+1)."""
import torch


def calendario(T=100, beta_inicio=1e-4, beta_fin=0.12, device='cpu'):
    """T1. Dict con beta, alpha y alpha_bar: tensores float32 [T].

    beta lineal; alpha=1-beta; alpha_bar=producto acumulado de alpha.
    Exigir T>=2 y 0<beta_inicio<=beta_fin<1. No cambiar al cargar pesos.
    """
    # TODO T1
    raise NotImplementedError("Completa T1")


def coeficiente(vector, t):
    """Proporcionada: extrae un coeficiente por imagen; [B] -> [B,1,1,1]."""
    return vector[t].reshape(-1, 1, 1, 1)


def q_sample(x0, t, ruido, schedule):
    """T2. x0 y ruido [B,1,28,28]; t long [B]. Devuelve x_t, misma forma.

    x0 en [-1,1]; ruido normal estándar. No recortar x_t a [-1,1].
    Todos los tensores deben estar en el mismo dispositivo.
    """
    # TODO T2
    raise NotImplementedError("Completa T2")


def training_loss(modelo, x0, t, ruido, schedule):
    """T3. MSE escalar media de TODOS los elementos entre ruido real y predicho.

    Usar q_sample y modelo(x_t,t). Mantener el grafo para backward().
    t y ruido se suministran para permitir comprobaciones reproducibles.
    """
    # TODO T3
    raise NotImplementedError("Completa T3")


def p_sample(modelo, xt, t, ruido, schedule):
    """T4. Un paso inverso DDPM; misma forma que xt.

    mu=(xt-beta/sqrt(1-alpha_bar)*modelo(xt,t))/sqrt(alpha).
    Usamos varianza beta (no posterior): sumar sqrt(beta)*ruido SOLO si t>0.
    t es [B], puede contener distintos índices. No recortar estados intermedios.
    """
    # TODO T4
    raise NotImplementedError("Completa T4")


@torch.no_grad()
def generar(modelo, schedule, n=16, semilla=123):
    """T5. Devuelve (imagenes CPU [n,1,28,28], trayectoria dict[int,tensor CPU]).

    Crear Generator del dispositivo de schedule['beta'], manual_seed(semilla).
    Crear x_T normal estándar. Recorrer TODOS los índices T-1,...,0.
    Usar p_sample con ruido nuevo en cada paso, modelo.eval() y sin gradientes.
    Guardar estados con claves T (inicial), T//2, T//4 y 0 (final).
    Tras ejecutar índice i, el estado tiene clave i. No recortar el resultado.
    Repetir semilla y dispositivo permite comparar pesos con los mismos ruidos.
    """
    # TODO T5
    raise NotImplementedError("Completa T5")
