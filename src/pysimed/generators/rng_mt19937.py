from typing import Any

import numpy.typing

######################################################################
# Include a global variable BENCHMARK to allow us to choose between:
#       BENCHMARK == True:  use R's simEd generator for benchmarking
#                 == False: use numpy's MT19937 etc.
#
# To use, at command line:
#       BENCHMARK=True python [executable].py
# 
import os
BENCHMARK: bool = os.getenv('BENCHMARK', 'false').lower() == 'true'

if BENCHMARK:
    print(f"******************************************************")
    print(f">>> BENCHMARKING using R's simEd uniform generator <<<")
    print(f"******************************************************")

    ### imports for using R simEd generator
    # (silence UserWarnings only while importing rpy2; a global filter would
    # also hide pysimed's own warnings, e.g., about jobImage)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        import rpy2.robjects as robjects
        from rpy2.robjects.packages import importr
    import numpy
else:
    ### imports for using numpy.random's MT19937 generator w/ streams
    from numpy.random import MT19937, Generator, SeedSequence


######################################################################
class rng:
    ''' This class implements a wrapper around numpy's MT19937 generator
        to allow for a streams implementation, i.e., where we can have a
        different stream of random numbers for each different stochastic
        component.  

        Each wrapper method will do the right thing to pull and then update 
        the state of the particular stream.
    '''

    # class-level variables
    # 128 is arbitrary; under BENCHMARK the streams are R's, of which simEd
    # has 25 (simEd_max_streams), so the checks refuse a stream R would
    _num_streams: int = 25 if BENCHMARK else 128
    _streams:     list[Any] = [None] * _num_streams

    # class variables for R-simEd-generator benchmarking
    _base    = None  #  eventually, = importr('base')
    _rstream = None  #              = importr('simEd')

    ############################################################################
    @classmethod
    def num_streams(cls) -> int: return cls._num_streams

    ############################################################################
    @classmethod
    def set_seed(cls, seed: int | None = None) -> None:
        if not BENCHMARK:
            # using numpy.random's MT19937               
            # https://numpy.org/doc/stable/reference/random/bit_generators/mt19937.html
            seed_seq = SeedSequence(seed)
            bit_generator = MT19937(seed_seq)
        
            for i in range(cls._num_streams):
                cls._streams[i] = Generator(bit_generator)
                # chain the BitGenerators
                bit_generator = bit_generator.jumped()
        else:
            # use R's simEd generator for benchmarking
            if cls._base is None:
                cls._base = importr("base")
                cls._rstream = importr("simEd")
                robjects.r("library(simEd)")
            # as R's set.seed(NULL) does, None re-randomizes every stream
            # (skipping the call would silently continue from the current
            # state, and so could repeat an earlier seeded run)
            robjects.r("set.seed(NULL)" if seed is None
                       else f"set.seed({seed})")
        
    ############################################################################
    @classmethod
    def uniform(cls, a: float, b: float, which_stream: int = 0) -> float:
        ''' class-level method to generate floating-point values uniformly
            in [a,b), or in (a,b) if exclude_a is True
        Parameters:
            a: floating-point minimum value of the distribution
            b: floating-point maximum value of the distribution
            which_stream: integer value of stream in [0, rng.num_streams() - 1]
        Returns:
            a uniformly generated floating point value in either [a,b) or (a,b)
        '''
        #return cls._streams[which_stream].uniform(a,b)

        if BENCHMARK:
            # R's U(0, 1) draw, scaled to [a, b) as numpy's uniform does
            u = robjects.r(f"vunif(1, 0, 1, stream = {which_stream + 1})")
            return a + (b - a) * float(u[0])
        else:
            return cls._streams[which_stream].uniform(a,b)

    ############################################################################
    @classmethod
    def uniforms(cls, n: int, which_stream: int = 0) -> numpy.ndarray:
        ''' class-level method to generate n floating-point values uniformly
            in [0,1) from one stream in a single call; the values (and the
            state of the stream afterward) are exactly those of n successive
            calls to uniform(0, 1, which_stream)
        Parameters:
            n: number of values to generate
            which_stream: integer value of stream in [0, rng.num_streams() - 1]
        Returns:
            a numpy array of n uniformly generated floating point values
        '''
        if BENCHMARK:
            # R's generator is called once per value, as in uniform()
            return numpy.array([cls.uniform(0, 1, which_stream)
                                for _ in range(n)])
        return cls._streams[which_stream].uniform(0.0, 1.0, size = n)

