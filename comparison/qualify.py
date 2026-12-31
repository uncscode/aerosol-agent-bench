"""Run as a script through run.py. Only public qualification points."""

import json
from types import SimpleNamespace

import numpy as np
import PyPartMC as pm
from particula.particles import get_kappa_kohler_critical_saturation_ratio
from pyrcel.thermo import Seq
from PySDM.physics.hygroscopicity import KappaKoehler
from scipy.optimize import minimize_scalar

T = 293.17673612638225
sigma = 0.073
const = SimpleNamespace(Rv=8.314472 / 0.018, rho_w=1000)
length = 4 * sigma / (const.Rv * const.rho_w * T)
env = pm.EnvState(
    {
        "rel_humidity": 0.0,
        "latitude": 0.0,
        "longitude": 0.0,
        "altitude": 0.0,
        "start_time": 0.0,
        "start_day": 0,
    }
)
env.set_temperature(T)
values = []
for dry, kappa in [(25e-9, 0.035), (55e-9, 0.85), (100e-9, 0.3), (220e-9, 0.85)]:
    rd = dry / 2
    s, wet = get_kappa_kohler_critical_saturation_ratio(kappa, dry, length)
    row = {"particula": [wet, s - 1]}
    for name, fn in [
        (
            "pysdm",
            lambda x, rd=rd, kappa=kappa: (
                KappaKoehler.RH_eq(const, rd * x, T, kappa, rd**3, sigma) - 1
            ),
        ),
        ("pyrcel", lambda x, rd=rd, kappa=kappa: float(Seq(rd * x, rd, T, kappa))),
    ]:
        opt = minimize_scalar(
            lambda x, fn=fn: -fn(x),
            bounds=(1, 100),
            method="bounded",
            options={"xatol": 1e-9},
        )
        assert opt.success and np.isfinite(opt.fun)
        row[name] = [dry * opt.x, -opt.fun]
    data = pm.AeroData(
        ({"H2O": [1000.0, 0, 0.018, 0, 0, 0]}, {"OC": [1500.0, 0, 0.1, kappa, 0, 0]})
    )
    particle = pm.AeroParticle(data, [0.0, 4 * np.pi * rd**3 / 3])
    row["pypartmc"] = [
        particle.crit_diameter(env),
        particle.crit_rel_humid(env) - 1,
    ]
    values.append([dry, kappa, row])
print(json.dumps(values))
