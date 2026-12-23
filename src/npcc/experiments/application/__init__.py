"""The weather application (A1): daily one-step forecasts at every station.

Temperature, relative humidity and pressure at a 24 h lead, one issue a day,
each station one daily series. Every regression -- the margins, every chain
factor, every pair direction -- is a one-step forecaster of one backend, and
the dew point and the mixing ratio are derived from each joint draw. The
command is ``npcc-application`` (:mod:`~npcc.experiments.application.cli`);
the configuration is ``configs/application_a1.toml``.
"""
