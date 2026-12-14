"""uavgeo: UAV real-time detection -> target geolocation -> uncertainty."""
from .camera import PinholeCamera
from .covariance import ErrorModel, TargetEstimate, error_budget, monte_carlo, propagate, unscented
from .dem import DEM, FlatDEM, GridDEM
from .ellipse import circular_error, error_ellipse, ellipse_polygon
from .geodesy import LocalFrame
from .geolocation import IDX, N_PARAMS, PARAM_GROUPS, PARAM_NAMES, GeolocationError, Geolocator, Scenario

__version__ = "0.1.0"
