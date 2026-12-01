Spectral bases, populations, and inference (0.8 / 0.9)
======================================================

Top-level entry points and objects exported directly from ``syncem`` and
``syncem.paper``.

Front-door functions
--------------------

Prediction and refinement
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: syncem.plan
.. autofunction:: syncem.spectral_basis
.. autofunction:: syncem.predict
.. autofunction:: syncem.convergence

Inference and model comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: syncem.fit
.. autofunction:: syncem.problem
.. autofunction:: syncem.compare

Paper presets and two-regime helpers
------------------------------------

Two-regime responses and physical-cell fitting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: syncem.paper.regime_basis
.. autofunction:: syncem.paper.energy_basis

Channel, cell, and statistics presets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: syncem.paper.channels
.. autofunction:: syncem.paper.cells
.. autofunction:: syncem.paper.specified

Population presets
~~~~~~~~~~~~~~~~~~

.. autofunction:: syncem.paper.population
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

Observing channels
~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Channels

Lattice and moment representations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Cells
.. autoclass:: syncem.CellTable
.. autoclass:: syncem.Lattice
.. autoclass:: syncem.MomentIndex
.. autoclass:: syncem.Moments
.. autoclass:: syncem.Legendre
.. autoclass:: syncem.AzimuthHarmonic
.. autoclass:: syncem.AzimuthFourier

Physical variables and units
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Variable
.. autoclass:: syncem.Quantity

Populations and distributions
-----------------------------

Declared and empirical populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Population
.. autoclass:: syncem.Samples
.. autoclass:: syncem.Ray

Conditional laws and fit variables
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Conditional
.. autoclass:: syncem.Free
.. autoclass:: syncem.FreeMoments
.. autoclass:: syncem.NonNegativeCells
.. autofunction:: syncem.family

Scalar distributions
~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Distribution
.. autoclass:: syncem.Delta
.. autoclass:: syncem.Uniform
.. autoclass:: syncem.Normal
.. autoclass:: syncem.LogNormal
.. autoclass:: syncem.Tabulated

Energy distributions
~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Maxwellian
.. autoclass:: syncem.PowerLaw
.. autoclass:: syncem.BrokenPowerLaw
.. autoclass:: syncem.PowerLawMixture
.. autoclass:: syncem.AgedPowerLaw

Angular distributions
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Isotropic
.. autoclass:: syncem.UniformAngle
.. autoclass:: syncem.UniformAzimuth
.. autoclass:: syncem.AzimuthDensity
.. autoclass:: syncem.AzimuthFactor

Faraday depth laws
~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.NoRotation
.. autoclass:: syncem.GaussianScreen
.. autoclass:: syncem.LaplaceScreen
.. autoclass:: syncem.GammaScreen
.. autoclass:: syncem.EmpiricalScreen
.. autoclass:: syncem.CumulantScreen

Kernels, phase laws, and capabilities
-------------------------------------

Physical and custom kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Kernel
.. autoclass:: syncem.ContinuumKernel
.. autoclass:: syncem.HarmonicKernel
.. autoclass:: syncem.HybridKernel
.. autoclass:: syncem.UserKernel
.. autofunction:: syncem.kernel

Phase laws
~~~~~~~~~~

.. autoclass:: syncem.PhaseLaw
.. autoclass:: syncem.FaradayRotation

Kernel capabilities
~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Modes
   :no-index:
.. autoclass:: syncem.Regime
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

Spectral bases and reusable statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

Observations and rank policies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.StokesData
.. autoclass:: syncem.UPRE
.. autoclass:: syncem.Rank
.. autoclass:: syncem.FullRank

Inference objectives and regularisation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.fitting.problem.Problem
   :members: constrain, log_prob, log_likelihood, profiled, solve, unconstrain
.. autoclass:: syncem.GaussianPrior
.. autoclass:: syncem.Penalty

Predictions and results
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syncem.Fit
.. autoclass:: syncem.Spectrum
.. autoclass:: syncem.Observable
.. autoclass:: syncem.Comparison

Accuracy checks and error records
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
