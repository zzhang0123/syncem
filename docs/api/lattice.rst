Spectral bases, populations, and inference (0.8 / 0.9)
======================================================

Top-level entry points and objects exported directly from ``syncem`` and
``syncem.paper``.

Front-door functions
--------------------

.. autofunction:: syncem.plan
.. autofunction:: syncem.spectral_basis
.. autofunction:: syncem.predict
.. autofunction:: syncem.fit
.. autofunction:: syncem.problem
.. autofunction:: syncem.compare
.. autofunction:: syncem.convergence

Paper presets and two-regime helpers
------------------------------------

.. autofunction:: syncem.paper.population
.. autofunction:: syncem.paper.regime_basis
.. autofunction:: syncem.paper.energy_basis
.. autofunction:: syncem.paper.channels
.. autofunction:: syncem.paper.cells
.. autofunction:: syncem.paper.specified
.. autofunction:: syncem.paper.e1
.. autofunction:: syncem.paper.e1m
.. autofunction:: syncem.paper.e2
.. autofunction:: syncem.paper.e3
.. autofunction:: syncem.paper.e4
.. autofunction:: syncem.paper.e4kp
.. autofunction:: syncem.paper.e5
.. autofunction:: syncem.paper.e6

Channels, lattices, and coordinates
-----------------------------------

.. autoclass:: syncem.Channels
.. autoclass:: syncem.Cells
.. autoclass:: syncem.CellTable
.. autoclass:: syncem.Lattice
.. autoclass:: syncem.MomentIndex
.. autoclass:: syncem.Moments
.. autoclass:: syncem.Legendre
.. autoclass:: syncem.AzimuthHarmonic
.. autoclass:: syncem.AzimuthFourier
.. autoclass:: syncem.Variable
.. autoclass:: syncem.Quantity

Populations and distributions
-----------------------------

.. autoclass:: syncem.Population
.. autoclass:: syncem.Samples
.. autoclass:: syncem.Ray
.. autoclass:: syncem.FreeMoments
.. autoclass:: syncem.NonNegativeCells
.. autoclass:: syncem.Conditional
.. autoclass:: syncem.Free
.. autofunction:: syncem.family
.. autoclass:: syncem.Distribution
.. autoclass:: syncem.Delta
.. autoclass:: syncem.Uniform
.. autoclass:: syncem.Normal
.. autoclass:: syncem.LogNormal
.. autoclass:: syncem.Tabulated
.. autoclass:: syncem.Maxwellian
.. autoclass:: syncem.Isotropic
.. autoclass:: syncem.UniformAngle
.. autoclass:: syncem.UniformAzimuth
.. autoclass:: syncem.AzimuthDensity
.. autoclass:: syncem.AzimuthFactor
.. autoclass:: syncem.NoRotation
.. autoclass:: syncem.GaussianScreen
.. autoclass:: syncem.LaplaceScreen
.. autoclass:: syncem.GammaScreen
.. autoclass:: syncem.EmpiricalScreen
.. autoclass:: syncem.CumulantScreen
.. autoclass:: syncem.PowerLaw
.. autoclass:: syncem.BrokenPowerLaw
.. autoclass:: syncem.PowerLawMixture
.. autoclass:: syncem.AgedPowerLaw

Kernels, phase laws, and capabilities
-------------------------------------

.. autoclass:: syncem.Kernel
.. autoclass:: syncem.ContinuumKernel
.. autoclass:: syncem.HarmonicKernel
.. autoclass:: syncem.HybridKernel
.. autoclass:: syncem.UserKernel
.. autofunction:: syncem.kernel
.. autoclass:: syncem.Modes
   :no-index:
.. autoclass:: syncem.Regime
.. autoclass:: syncem.PhaseLaw
.. autoclass:: syncem.FaradayRotation
.. autoclass:: syncem.Similarity
.. autoclass:: syncem.FieldScalingRelation
.. autoclass:: syncem.Beaming
.. autoclass:: syncem.Parity
.. autoclass:: syncem.EnergyWindow
.. autoclass:: syncem.ReferenceDensity
.. autoclass:: syncem.Lines
.. autoclass:: syncem.AnalyticTaylor
.. autoclass:: syncem.HostOnly

Bases, fitting, and results
---------------------------

.. autoclass:: syncem.SpectralBasis
   :members: at, build, design, direct, fit, load, moments, predict, save, select, with_order
.. autoclass:: syncem.BasisSum
.. autoclass:: syncem.RegimeBasis
   :members: build, fit, fit_family, moments, predict, problem
.. autoclass:: syncem.HarmonicShapeBasis
   :members: build, moments, predict, at, spacing, z_edges
   :exclude-members: __init__, __new__
.. autoclass:: syncem.HarmonicShapeStatistics
   :members: save, load
   :exclude-members: __init__, __new__
.. autoclass:: syncem.StokesData
.. autoclass:: syncem.UPRE
.. autoclass:: syncem.Rank
.. autoclass:: syncem.FullRank
.. autoclass:: syncem.fitting.problem.Problem
   :members: constrain, log_prob, log_likelihood, profiled, solve, unconstrain
.. autoclass:: syncem.GaussianPrior
.. autoclass:: syncem.Penalty
.. autoclass:: syncem.Fit
.. autoclass:: syncem.Spectrum
.. autoclass:: syncem.Observable
.. autoclass:: syncem.Comparison
.. autoclass:: syncem.AccuracyCheck
.. autoclass:: syncem.Ledger
.. autoclass:: syncem.ErrorTerm
   :no-index:

Exceptions
----------

.. autoexception:: syncem.UnitError
.. autoexception:: syncem.RoleError
.. autoexception:: syncem.RegimeError
.. autoexception:: syncem.SpecifiedMismatch
.. autoexception:: syncem.NothingToPredict
.. autoexception:: syncem.DataError
.. autoexception:: syncem.DepthExpansionError
.. autoexception:: syncem.SizeError
.. autoexception:: syncem.ImproperPosterior
