Ji formalism in JAX as given in https://arxiv.org/abs/2109.10373. The code uses all kinematic orders for the calculation of cross section instead of a kinematic twist exapansion. 

For comparision, BKM formalism in JAX is also provided. 

Included test file shows plots for kinematics given in the Ji paper amongst some other kinematic settings. The plots also include comparisions with the BKM10 formalism (with and without a twist-3 Wandzura–Wilczek contribution)
The test file also shows how to call the JI/BKM functions to obtain cross sections. Both formalisms can use either the dipole or Kelly (default) form factor parameterisations. Ji's paper uses the dipole approximation and so does the test file.
For the moment, only $d^4\sigma$ and $\Delta^4\sigma$ are returned. 

Ji formalism also have $\alpha$ and $\beta$ parameters as inputs. The plot labels correspond to:

- BKM (WW): BKM formalism with WW contribution
- BKM (T2): BKM formalism at twist-2 order
- Ji BKM: Ji formalism with $\alpha=1/2$ and $\beta=1/2$
- Ji COV: Ji formalism with $\alpha=0$ and no $\beta$ dependence (default)
- Ji UVA: Ji formalism with $\alpha=1$ and $\beta=1$

