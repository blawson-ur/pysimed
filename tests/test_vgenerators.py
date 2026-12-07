''' Tests for the v* generators other than vunif, vexp and vbinom'''
from __future__ import annotations

import math
from typing import Any

import pytest

import pysimed
from pysimed import set_seed
from pysimed.generators import generators_continuous, generators_discrete
from pysimed.generators.rng_mt19937 import BENCHMARK

pytestmark = pytest.mark.skipif(
    BENCHMARK, reason='these tests assume the numpy generator, not R via rpy2')

U: list[float] = [0.01, 0.2, 0.5, 0.77, 0.99]

# function, positional arguments, keyword arguments, R's quantiles at U
# (R 2.1.0)
CASES: list[tuple[str, tuple[Any, ...], dict[str, Any], list[float]]] = [
    ('vbeta', (3, 1), {}, [0.215443469, 0.584803548, 0.793700526, 0.916565645, 0.996655493]),
    ('vbeta', (3, 1, 2), {}, [0.274394551, 0.655882582, 0.837795728, 0.936250825, 0.997489783]),
    ('vcauchy', (3, 1), {}, [-28.820516, 1.62361808, 3.0, 4.13427735, 34.820516]),
    ('vchisq', (3,), {}, [0.114831802, 1.00517401, 2.36597388, 4.3087186, 11.3448667]),
    ('vchisq', (3, 2), {}, [0.221918791, 1.84996758, 4.13751512, 7.17236614, 17.1624571]),
    ('vfd', (5, 5), {}, [0.0911824671, 0.448930039, 1.0, 2.01600304, 10.9670207]),
    ('vfd', (1, 2, 10), {}, [0.587895057, 4.94613959, 13.9683246, 40.1804554, 1092.58188]),
    ('vgamma', (5,), {'scale': 3}, [3.83731824, 9.26861888, 14.0127266, 19.3320386, 34.8138767]),
    ('vlnorm', (5, 0.5), {}, [46.3780396, 97.4353794, 148.413159, 214.739019, 474.933093]),
    ('vlogis', (5, 0.5), {}, [2.70244007, 4.30685282, 5.0, 5.6041556, 7.29755993]),
    ('vnorm', (3, 2), {}, [-1.65269575, 1.31675753, 3.0, 4.4776937, 7.65269575]),
    ('vt', (4,), {}, [-3.74694739, -0.940964577, 0.0, 0.816596072, 3.74694739]),
    ('vt', (5, 10), {}, [5.43612799, 8.14832945, 10.7018395, 14.1230726, 30.5401221]),
    ('vweibull', (2, 0.5), {}, [0.0501256817, 0.236190364, 0.416277306, 0.606150965, 1.07298301]),
    ('vgeom', (0.25,), {}, [0.0, 0.0, 2.0, 5.0, 16.0]),
    ('vnbinom', (10, 0.25), {}, [10.0, 21.0, 29.0, 37.0, 60.0]),
    ('vnbinom', (10,), {'mu': 10}, [2.0, 6.0, 9.0, 13.0, 23.0]),
    ('vnbinom', (2.5, 0.4), {}, [-0.0, 1.0, 3.0, 6.0, 14.0]),
    ('vpois', (5,), {}, [1.0, 3.0, 5.0, 7.0, 11.0]),
]


@pytest.fixture
def fixed_u(monkeypatch: pytest.MonkeyPatch) -> None:
    ''' Make every generator invert the same five uniforms, U'''
    for module in (generators_continuous, generators_discrete):
        monkeypatch.setattr(module, '_generate_uniforms',
                            lambda n, stream=0, antithetic=False: list(U))


@pytest.mark.parametrize('name, args, kwargs, expected', CASES)
def test_variates_match_r(fixed_u: None, name: str, args: tuple[Any, ...],
                          kwargs: dict[str, Any], expected: list[float]
                         ) -> None:
    ''' The variates are R's quantiles of u'''
    out = getattr(pysimed, name)(5, *args, **kwargs)
    assert out == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize('name, args, kwargs, expected', CASES)
def test_scalar_list_and_dict(name: str, args: tuple[Any, ...],
                              kwargs: dict[str, Any], expected: list[float]
                             ) -> None:
    ''' One variate is a scalar, several a list, and asDict adds the u'''
    fn = getattr(pysimed, name)
    assert isinstance(fn(1, *args, **kwargs), (int, float))
    assert len(fn(4, *args, **kwargs)) == 4
    both = fn(3, *args, asDict=True, **kwargs)
    assert sorted(both) == ['u', 'x'] and len(both['u']) == len(both['x']) == 3


@pytest.mark.parametrize('name, args, kwargs, expected', CASES)
def test_streams_and_antithetic(name: str, args: tuple[Any, ...],
                                kwargs: dict[str, Any], expected: list[float]
                               ) -> None:
    ''' The same seed and stream repeat; antithetic uses 1 - u'''
    fn = getattr(pysimed, name)
    set_seed(11)
    first = fn(6, *args, stream=3, **kwargs)
    set_seed(11)
    assert fn(6, *args, stream=3, **kwargs) == first
    set_seed(11)
    plain = fn(6, *args, stream=3, asDict=True, **kwargs)
    set_seed(11)
    anti = fn(6, *args, stream=3, antithetic=True, asDict=True, **kwargs)
    assert anti['u'] == pytest.approx([1 - v for v in plain['u']])


@pytest.mark.parametrize('call', [
    lambda: pysimed.vbeta(3, 0, 2), lambda: pysimed.vbeta(3, 2, 2, ncp=-1),
    lambda: pysimed.vcauchy(3, scale=0), lambda: pysimed.vchisq(3, 0),
    lambda: pysimed.vchisq(3, 2, ncp=-0.5), lambda: pysimed.vfd(3, 0, 2),
    lambda: pysimed.vfd(3, 2, -1), lambda: pysimed.vgamma(3, 0),
    lambda: pysimed.vgamma(3, 2, rate=2, scale=3),
    lambda: pysimed.vgamma(3, 2, rate=0), lambda: pysimed.vgeom(3, 0),
    lambda: pysimed.vgeom(3, 1), lambda: pysimed.vlnorm(3, sdlog=0),
    lambda: pysimed.vlogis(3, scale=-1), lambda: pysimed.vnbinom(3, 0, 0.5),
    lambda: pysimed.vnbinom(3, 2, prob=1.5),
    lambda: pysimed.vnbinom(3, 2, prob=0.5, mu=2),
    lambda: pysimed.vnbinom(3, 2), lambda: pysimed.vnorm(3, sd=0),
    lambda: pysimed.vpois(3, 0), lambda: pysimed.vt(3, 0),
    lambda: pysimed.vt(3, 2, ncp=40), lambda: pysimed.vweibull(3, 0),
    lambda: pysimed.vweibull(3, 2, scale=0), lambda: pysimed.vnorm(0),
    lambda: pysimed.vnorm(3, stream=500),
])
def test_bad_arguments(call: Any) -> None:
    ''' Out-of-range arguments are errors, as in R'''
    with pytest.raises(ValueError):
        call()


def test_wrong_types() -> None:
    ''' Arguments of the wrong type are TypeErrors'''
    with pytest.raises(TypeError):
        pysimed.vnorm(3, mean='a')                        # type: ignore
    with pytest.raises(TypeError):
        pysimed.vgamma(3, 2, rate='a')                    # type: ignore


@pytest.mark.parametrize('name, args', [
    ('vbeta', (3,)), ('vgamma', ()), ('vgeom', ()), ('vnbinom', ()),
    ('vpois', ()), ('vt', ()), ('vweibull', ()), ('vchisq', ()),
    ('vfd', (2,))])
def test_missing_required_arguments(name: str, args: tuple[Any, ...]) -> None:
    ''' A required parameter left out is a TypeError'''
    with pytest.raises(TypeError):
        getattr(pysimed, name)(3, *args)


def test_gamma_rate_and_scale_agree() -> None:
    ''' rate and scale are alternatives, and may both be given if they agree'''
    set_seed(5)
    by_scale = pysimed.vgamma(4, 3, scale=0.5)
    set_seed(5)
    assert pysimed.vgamma(4, 3, rate=2) == pytest.approx(by_scale)
    set_seed(5)
    assert pysimed.vgamma(4, 3, rate=2, scale=0.5) == pytest.approx(by_scale)


@pytest.mark.parametrize('call', [
    lambda: pysimed.vexp(1, rate=math.nan),
    lambda: pysimed.vnorm(1, mean=math.nan),
    lambda: pysimed.vbinom(1, 3, math.nan),
    lambda: pysimed.vbeta(1, 2, 2, ncp=math.nan),
])
def test_nan_parameters_are_refused(call: Any) -> None:
    ''' NaN would give NaN variates (a garbage integer for the discrete
    distributions); R's checkVal refuses NA, and validate calls NaN not a
    number'''
    with pytest.raises(TypeError, match='not nan'):
        call()


@pytest.mark.parametrize('call', [
    lambda: pysimed.vexp(1, rate=math.inf),
    lambda: pysimed.vunif(1, -math.inf, 0.0),
    lambda: pysimed.vpois(1, math.inf),
    lambda: pysimed.vnbinom(1, 3, mu=math.inf),
])
def test_infinite_parameters_are_refused(call: Any) -> None:
    ''' As everywhere in the package (R's checkVal lets Inf through)'''
    with pytest.raises(ValueError, match='must be finite'):
        call()


def test_whole_floats_are_integers_as_in_r() -> None:
    ''' n, size, stream and the seed take any whole number, as R's checkVal
    does; the result is the same as for the int'''
    set_seed(1_000_000)
    as_ints = pysimed.vbinom(3, 10, 0.5, stream=2)
    set_seed(1e6)
    assert pysimed.vbinom(3.0, 10.0, 0.5, stream=2.0) == as_ints
    with pytest.raises(ValueError, match="'n' must be"):
        pysimed.vexp(2.5)


@pytest.mark.parametrize('seed', [0, -5, 2.5])
def test_seed_must_be_a_positive_whole_number(seed: float) -> None:
    ''' As R's set.seed requires for the simEd streams'''
    with pytest.raises(ValueError, match="'seed' must be"):
        set_seed(seed)


def test_vunif_needs_min_below_max() -> None:
    ''' R stops when min >= max (the port returned NaN for min == max)'''
    with pytest.raises(ValueError, match="'min_' < 'max_'"):
        pysimed.vunif(1, 1.0, 1.0)
