"""
afem_interactivo.py  —  AFEM paso a paso en el dominio L
=========================================================
Pausa en cada iteracion: presionar Enter para refinar.

Cuatro paneles actualizados en cada paso:
  1. Estimador eta_T (escala log) con triangulos marcados en rojo
  2. Solucion FEM u_h
  3. Solucion exacta u_ex  (referencia visual)
  4. Curva de convergencia acumulada (log-log)

Uso:
  python afem_interactivo.py          # interactivo
  python afem_interactivo.py --test   # corre sin pausa (headless)

Jupyter:
  Agregar al inicio del notebook:   %matplotlib widget
  Luego importar y llamar:          run_interactivo()
"""

import sys
import numpy as np
import matplotlib
# Si hay problemas con la ventana, probar: matplotlib.use('Qt5Agg') o 'TkAgg'
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm
from matplotlib.colors import Normalize as MplNorm   # evitar colision con ngsolve
from matplotlib.gridspec import GridSpec

from netgen.geom2d import SplineGeometry
from ngsolve import *

# ----------------------------------------------------------
# Parametros globales
# ----------------------------------------------------------
GAMMA   = 2 / 3     # exponente de la singularidad: gamma = pi / (3pi/2)
EPS     = 1e-30     # regularizacion r -> 0

N_ITER  = 15        # numero de iteraciones AFEM
THETA_D = 0.5       # parametro de Dorfler  (theta in (0,1))
MAXH0   = 0.5       # tamano de malla inicial

# ----------------------------------------------------------
# Solucion exacta como CoefficientFunctions de NGSolve
#
# Dominio L = (-1,1)^2 \ [0,1]x[0,1], vertice reentrante en (0,0)
# Angulo interior: alpha = 3*pi/2  =>  gamma = pi/alpha = 2/3
#
# psi en [0, 3*pi/2]:  psi = 0 en la arista y=0 (notch inferior)
#                      psi = 3*pi/2 en la arista x=0 (notch izquierdo)
# Formula:  psi = 2*pi - theta  si theta > 0  (Q2)
#           psi = -theta        si theta <= 0  (Q3, Q4)
#
# u(r, psi) = r^gamma * sin(gamma * psi)
# ----------------------------------------------------------
_th  = atan2(y, x)
_psi = IfPos(_th, 2*pi - _th, -_th)
_r   = sqrt(x**2 + y**2 + EPS)
_sp  = sin(GAMMA * _psi)
_cp  = cos(GAMMA * _psi)

U_EX  = _r**GAMMA * _sp
# Gradiente exacto:  du/dx = gamma * r^(gamma-2) * [x*sin + y*cos]
#                    du/dy = gamma * r^(gamma-2) * [y*sin - x*cos]
DU_X  = GAMMA * _r**(GAMMA-2) * (x * _sp + y * _cp)
DU_Y  = GAMMA * _r**(GAMMA-2) * (y * _sp - x * _cp)


# ----------------------------------------------------------
# 1. Malla del dominio L
# ----------------------------------------------------------
def make_mesh(maxh: float = MAXH0) -> Mesh:
    geo  = SplineGeometry()
    pts  = [(-1,-1), (1,-1), (1,0), (0,0), (0,1), (-1,1)]
    pids = [geo.AddPoint(px, py) for px, py in pts]
    n    = len(pids)
    for i in range(n):
        geo.Append([pids[i], pids[(i+1) % n]])
    return Mesh(geo.GenerateMesh(maxh=maxh))


# ----------------------------------------------------------
# 2. Solver FEM P1 con Dirichlet desde la solucion exacta
# ----------------------------------------------------------
def solve(mesh: Mesh):
    fes  = H1(mesh, order=1, dirichlet=".*")
    u, v = fes.TnT()
    a    = BilinearForm(fes);  a += grad(u) * grad(v) * dx;  a.Assemble()
    f    = LinearForm(fes);    f.Assemble()   # f = 0
    gfu  = GridFunction(fes)
    gfu.Set(U_EX, BND)
    rv   = f.vec.CreateVector()
    rv.data = f.vec - a.mat * gfu.vec
    gfu.vec.data += a.mat.Inverse(fes.FreeDofs()) * rv
    return gfu, fes


# ----------------------------------------------------------
# 3. Estimador residual (solo saltos, f = 0)
#
#   eta_T^2 = (1/2) * sum_{l in dT n E_int}  h_T * |l| * jump(du_h/dn)^2
#
# Para P1: jump es constante en cada arista, integral = |l| * jump^2
# (phi + phi.Other()) distribuye la contribucion a ambos elementos.
# dx(skeleton=True) integra solo sobre aristas interiores.
# ----------------------------------------------------------
def calc_estimator(mesh: Mesh, gfu) -> np.ndarray:
    n_cf = specialcf.normal(2)
    h_cf = specialcf.mesh_size
    fes_P0 = L2(mesh, order=0)
    phi    = fes_P0.TestFunction()
    jmp    = (grad(gfu) - grad(gfu).Other()) * n_cf
    rhs    = LinearForm(fes_P0)
    rhs   += 0.5 * h_cf * jmp**2 * (phi + phi.Other()) * dx(skeleton=True)
    rhs.Assemble()
    return np.abs(np.array(rhs.vec))   # eta_T^2 por elemento


# ----------------------------------------------------------
# 4. Error H^1 exacto
# ----------------------------------------------------------
def calc_h1_error(mesh: Mesh, gfu) -> float:
    cf  = (DU_X - grad(gfu)[0])**2 + (DU_Y - grad(gfu)[1])**2
    return float(np.sqrt(abs(Integrate(cf, mesh, order=12))))


# ----------------------------------------------------------
# 5. Marcado de Dorfler
# ----------------------------------------------------------
def dorfler(eta2: np.ndarray, theta: float = THETA_D) -> set:
    total  = eta2.sum()
    order  = np.argsort(eta2)[::-1]
    cumsum = np.cumsum(eta2[order])
    n_mark = int(np.searchsorted(cumsum, theta**2 * total)) + 1
    return set(order[:n_mark].tolist())


# ----------------------------------------------------------
# 6. Refinamiento
# ----------------------------------------------------------
def refine_marked(mesh: Mesh, marked: set):
    for i in range(mesh.ne):
        mesh.SetRefinementFlag(ElementId(VOL, i), i in marked)
    mesh.Refine()


# ----------------------------------------------------------
# 7. Extraccion de datos para matplotlib
# ----------------------------------------------------------
def mesh_arrays(mesh: Mesh):
    coords = np.array([(v.point[0], v.point[1]) for v in mesh.vertices])
    tris   = np.array([[v.nr for v in el.vertices]
                        for el in mesh.Elements(VOL)])
    return coords, tris


def vertex_values(gfu) -> np.ndarray:
    """
    Extrae valores en los vertices de una GridFunction P1.
    Para H1(order=1) los DOFs son los vertices, en el mismo orden.
    """
    vec = np.array(gfu.vec)
    nv  = sum(1 for _ in gfu.space.mesh.vertices)
    if len(vec) == nv:
        return vec.copy()
    # Fallback: mapeo explícito DOF -> vertice
    vals = np.zeros(nv)
    sp   = gfu.space
    for v in gfu.space.mesh.vertices:
        dnrs = sp.GetDofNrs(NodeId(VERTEX, v.nr))
        if dnrs:
            vals[v.nr] = vec[dnrs[0]]
    return vals


def exact_at_vertices(mesh: Mesh) -> np.ndarray:
    """Proyeccion P1 de U_EX en los vertices del mesh."""
    fes_tmp = H1(mesh, order=1)
    gf_tmp  = GridFunction(fes_tmp)
    gf_tmp.Set(U_EX)
    return vertex_values(gf_tmp)


# ----------------------------------------------------------
# 8. Setup de la figura (solo la primera vez)
# ----------------------------------------------------------
def setup_figure():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#f8f8f8")
    return fig


# ----------------------------------------------------------
# 9. Dibujar un paso  (limpia TODA la figura para evitar
#    acumulacion de colorbars entre iteraciones)
# ----------------------------------------------------------
def draw_step(fig, _axes_unused, it, n_iter,
              coords, tris, eta2, u_vals, u_ref,
              ndof, err, eta_g, marked,
              dofs_h, err_h, eta_h):

    # Limpiar figura completa (incluye ejes de colorbars anteriores)
    fig.clf()
    fig.patch.set_facecolor("#f8f8f8")

    gs      = GridSpec(2, 3, figure=fig,
                       height_ratios=[2.8, 1.5],
                       hspace=0.48, wspace=0.30)
    ax_eta  = fig.add_subplot(gs[0, 0])
    ax_uh   = fig.add_subplot(gs[0, 1])
    ax_uex  = fig.add_subplot(gs[0, 2])
    ax_conv = fig.add_subplot(gs[1, :])

    triang = mtri.Triangulation(coords[:, 0], coords[:, 1], tris)
    eta_T  = np.sqrt(np.abs(eta2))

    for ax in [ax_eta, ax_uh, ax_uex]:
        ax.set_aspect("equal");  ax.axis("off")

    # ---- Panel 1: estimador + marcados ----
    mn = eta_T[eta_T > 0].min() if np.any(eta_T > 0) else 1e-14
    mx = eta_T.max() if eta_T.max() > mn else mn * 10
    tc1 = ax_eta.tripcolor(triang, facecolors=eta_T,
                            norm=LogNorm(vmin=mn, vmax=mx),
                            cmap="YlOrRd", alpha=0.92, edgecolors="none")
    ax_eta.triplot(triang, color="gray", lw=0.30, alpha=0.40)
    for idx in marked:
        poly = coords[tris[idx]]
        ax_eta.fill(poly[:, 0], poly[:, 1],
                    color="crimson", alpha=0.52, zorder=4, lw=0)
    fig.colorbar(tc1, ax=ax_eta, label=r"$\eta_T$", shrink=0.88, format="%.1e")
    pct = 100 * len(marked) / max(len(tris), 1)
    ax_eta.set_title(
        rf"Estimador $\eta_T$  (iter {it}/{n_iter})"
        f"\nN = {ndof}  |  "
        rf"$\eta_\Omega = {eta_g:.2e}$  |  "
        f"{len(marked)} marcados ({pct:.0f}%)",
        fontsize=8.5
    )
    ax_eta.plot(0, 0, "k*", ms=7, zorder=6)   # vertice reentrante

    # ---- Panel 2: solucion FEM ----
    vlo, vhi = u_vals.min(), u_vals.max()
    if vhi - vlo < 1e-12:
        vhi = vlo + 1e-10
    tc2 = ax_uh.tripcolor(triang, u_vals,
                           norm=MplNorm(vmin=vlo, vmax=vhi),
                           cmap="viridis", shading="gouraud")
    ax_uh.triplot(triang, color="white", lw=0.18, alpha=0.22)
    fig.colorbar(tc2, ax=ax_uh, shrink=0.88, format="%.2f")
    ax_uh.set_title(
        rf"Solucion FEM $u_h$"
        f"\n"
        rf"$\|e\|_{{H^1}} = {err:.2e}$",
        fontsize=8.5
    )
    ax_uh.plot(0, 0, "k*", ms=7, zorder=6)

    # ---- Panel 3: solucion exacta ----
    tc3 = ax_uex.tripcolor(triang, u_ref,
                            norm=MplNorm(vmin=u_ref.min(), vmax=u_ref.max()),
                            cmap="viridis", shading="gouraud")
    ax_uex.triplot(triang, color="white", lw=0.18, alpha=0.22)
    fig.colorbar(tc3, ax=ax_uex, shrink=0.88, format="%.2f")
    ax_uex.set_title(
        r"Solucion exacta $u = r^{2/3}\sin(2\psi/3)$"
        "\n"
        r"$u \in H^1\!(\Omega)$ pero $u \notin H^2\!(\Omega)$",
        fontsize=8.5
    )
    ax_uex.plot(0, 0, "k*", ms=7, zorder=6)

    # ---- Panel 4: convergencia ----
    if len(dofs_h) >= 2:
        ax_conv.loglog(dofs_h, err_h, "b-o", ms=5, lw=2,
                       label=r"AFEM  $\|e\|_{H^1}$")
        ax_conv.loglog(dofs_h, eta_h, "b--s", ms=4, lw=1.5, alpha=0.7,
                       label=r"AFEM  $\eta_\Omega$")
        if len(dofs_h) >= 3:
            N_ref = np.array([dofs_h[1], dofs_h[-1]], dtype=float)
            ax_conv.loglog(N_ref, err_h[1] * (N_ref[0] / N_ref)**0.5,
                           "k:", lw=1.5, label=r"$O(N^{-1/2})$ optimo")
        ax_conv.legend(fontsize=9, loc="upper right")
    elif len(dofs_h) == 1:
        ax_conv.scatter(dofs_h, err_h, s=70, color="navy", zorder=5)
    ax_conv.set_xlabel("Grados de libertad  $N$", fontsize=10)
    ax_conv.set_ylabel(r"$\|u - u_h\|_{H^1(\Omega)}$", fontsize=10)
    ax_conv.set_title("Convergencia AFEM  (actualizada en cada iteracion)", fontsize=9)
    ax_conv.grid(True, which="both", alpha=0.30)

    # ---- Titulo general ----
    fig.suptitle(
        f"AFEM  —  dominio L  |  Iteracion {it} / {n_iter}"
        rf"  |  $u = r^{{2/3}}\sin(2\psi/3)$,  $\gamma = 2/3$",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.canvas.draw()
    fig.canvas.flush_events()


# ----------------------------------------------------------
# 10. Bucle AFEM interactivo
# ----------------------------------------------------------
def run_interactivo(n_iter: int = N_ITER,
                    maxh0:  float = MAXH0,
                    theta_d: float = THETA_D,
                    headless: bool = False):
    """
    Bucle AFEM paso a paso.

    headless=True: corre sin pausas (util para tests y scripting).
    headless=False (default): pausa en cada iteracion esperando Enter.
    """
    mesh = make_mesh(maxh0)
    dofs_h, err_h, eta_h = [], [], []

    if not headless:
        plt.ion()
    else:
        matplotlib.use("Agg")

    fig = setup_figure()
    axes = {}   # axes se recrean en cada iteracion dentro de draw_step
    if not headless:
        plt.show()

    print()
    print("=" * 62)
    print("  AFEM interactivo  —  dominio L")
    print(f"  theta_Dorfler = {theta_d}   iteraciones maximas = {n_iter}")
    print("=" * 62)
    print(f"  {'it':>3}  {'N':>6}  {'||e||_H1':>12}  "
          f"{'eta_global':>12}  {'eff':>7}  {'marcados':>8}")
    print("  " + "-" * 55)

    for it in range(n_iter):

        gfu, fes = solve(mesh)
        eta2     = calc_estimator(mesh, gfu)
        eta_g    = float(np.sqrt(eta2.sum()))
        err      = calc_h1_error(mesh, gfu)
        marked   = dorfler(eta2, theta=theta_d)
        ndof     = fes.ndof

        dofs_h.append(ndof)
        err_h.append(err)
        eta_h.append(eta_g)

        eff = eta_g / err if err > 1e-14 else float("nan")
        print(f"  {it+1:>3}  {ndof:>6}  {err:>12.4e}  "
              f"{eta_g:>12.4e}  {eff:>7.3f}  {len(marked):>8}")

        coords, tris = mesh_arrays(mesh)
        u_vals       = vertex_values(gfu)
        u_ref        = exact_at_vertices(mesh)

        draw_step(fig, axes, it + 1, n_iter,
                  coords, tris, eta2, u_vals, u_ref,
                  ndof, err, eta_g, marked,
                  dofs_h, err_h, eta_h)

        # Pausa interactiva
        if not headless and it < n_iter - 1:
            try:
                input(f"\n  >>> [Enter] para pasar a la iteracion {it+2}"
                      f"  (Ctrl+C para salir) ... ")
            except KeyboardInterrupt:
                print("\n  Interrumpido por el usuario.")
                break
        elif it == n_iter - 1:
            print(f"\n  Ultima iteracion ({n_iter}) completada.")

        refine_marked(mesh, marked)

    # Guardar figura final
    for ext in ("pdf", "png"):
        fig.savefig(f"afem_interactivo_final.{ext}",
                    bbox_inches="tight", dpi=150)
    print("\n  Guardado: afem_interactivo_final.pdf / .png")

    if not headless:
        plt.ioff()
        plt.show()

    return dofs_h, err_h, eta_h


# ----------------------------------------------------------
# Main
# ----------------------------------------------------------
if __name__ == "__main__":
    headless = "--test" in sys.argv
    run_interactivo(headless=headless)