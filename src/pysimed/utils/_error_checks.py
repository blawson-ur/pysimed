import inspect
import numpy.typing
import types

################################################################################
def _check_type_map(obj: object, type_: type) -> bool:
    ''' function to decide whether an object fails to be of a given type,
        treating numpy numbers as their Python counterparts and an int as
        acceptable where a float is expected
    Parameters:
        obj:   any python object
        type_: a Python or numpy type (not a UnionType)
    Returns:
        True if obj is NOT acceptable as type_, otherwise False
    '''
    # for each expected type, the types that may stand in for it
    accepted = {
        int:                   (int, numpy.integer),
        float:                 (float, int, numpy.floating, numpy.integer),
        complex:               (complex, numpy.complexfloating),
        bool:                  (bool, numpy.bool_),
        str:                   (str, numpy.str_),
        numpy.integer:         (numpy.integer, int),
        numpy.floating:        (numpy.floating, float),
        numpy.complexfloating: (numpy.complexfloating, complex),
        numpy.bool_:           (numpy.bool_, bool),
        numpy.str_:            (numpy.str_, str),
        numpy.object_:         (numpy.object_, object)
    }
    numeric = (int, float, complex,
               numpy.integer, numpy.floating, numpy.complexfloating)
    # a bool is an int to Python, but is not a number here (nor in R)
    if isinstance(obj, (bool, numpy.bool_)) and type_ in numeric:
        return True
    return not isinstance(obj, accepted.get(type_, (type_,)))

def _check_type(obj: object, type_: type | types.UnionType) -> None:
    ''' function to check the type of a given object, raising
        meaningful TypeError if wrong type
    Parameters:
        obj:   any python object
        type_: a Python type or UnionType of types (via |) 
    Raises:
        TypeError if any given object is not of the given type_
    '''
    if isinstance(type_, types.UnionType):
        good_type = False
        for t in type_.__args__:
            good_type |= not _check_type_map(obj, t)
        bad_type = not good_type
    else:
        bad_type = _check_type_map(obj, type_)

    if bad_type:
        caller_frame = inspect.stack()[1]
        caller_name  = caller_frame.function
        line_num     = caller_frame.lineno
        try:    type_name = type_.__name__
        except: type_name = type_  # UnionType
        msg = f"function '{caller_name}:{line_num}' requires type {type_name}, not {type(obj).__name__}"
        raise TypeError(msg)

################################################################################
def _check_range(obj:         int | float, 
               min_:        int | float | None = None, 
               max_:        int | float | None = None,
               msg:         str | None = None,
               include_min: bool = True,
               include_max: bool = True
              ) -> None:
    ''' function to check the range of a given object, raising 
        ValueError if out of range
    Parameters:
        obj:   int or float
        min_:  int or float corresponding to minimum value for obj;
                if None, min_ is ignored
        max_:  int or float corresponding to maximum value for obj;
                if None, max_ is ignored
        msg:   string indicating specific message to print on error;
                if None, uses a default message
        include_min: if False, min_ is excluded (open on left side)
        include_max: if False, max_ is excluded (opon on right side)
    Raises:
        TypeError if any given object is not of the given type_
    '''
    if min_ is not None: _check_type(obj, int | float)
    if max_ is not None: _check_type(obj, int | float)
    for _ in [include_min, include_max]: _check_type(_, bool)
    error = False; error_msg = ""
    if min_ is not None:
        if (include_min and obj < min_) or (not include_min and obj <= min_):
            lt = '>=' if include_min else '>'
            error_msg = f"{obj} (arg) {lt} {min_} (min)"
            error = True
    if max_ is not None:
        if (include_max and obj > max_) or (not include_max and obj >= max_):
            gt = '<=' if include_max else '<'
            if len(error_msg) > 0: error_msg += ", "
            error_msg += f"{obj} (arg) {gt} {max_} (max)"
            error = True
    if error:
        # call inspect. only if raising an error (for timing reasons)
        caller_frame = inspect.stack()[1]
        caller_name  = caller_frame.function
        line_num     = caller_frame.lineno
        msg = msg if msg is not None else f"function '{caller_name}:{line_num}' requires {error_msg}"
        raise ValueError(msg)

################################################################################
if __name__ == "__main__":
    try:
        _check_type(5, int)
        _check_type(3.14, float)
        _check_type("test", str)
        _check_type([1,2,3], list)
    except:
        raise RuntimeError("None of these _check_type tests should fail")
        

    try: _check_type("5", int)
    except Exception as err: print(err)

    try: _check_type(3, str)
    except Exception as err: print(err)

    try: _check_type([1,2,"3"], tuple)
    except Exception as err: print(err)

    try:
        _check_range(5, 0, 10)
        _check_range(3.14, 1.0, 3.2)
    except:
        raise RuntimeError("None of these _check_range tests should fail")

    try: _check_range(5, 0.0, 1.0)
    except Exception as err: print(err)

    try: _check_range(5, 0, 1)
    except Exception as err: print(err)

    try: _check_range(-5, 0, 1)
    except Exception as err: print(err)

    try: _check_range(3.14, 0.0, 1.0)
    except Exception as err: print(err)

    value = 3; type_ = int | float
    try: _check_type(value, type_)
    except Exception as err: print(err)
    else: print(f"{repr(value)} checks as type {type_}")

    value = 3.14; type_ = int | float
    try: _check_type(value, type_)
    except Exception as err: print(err)
    else: print(f"{repr(value)} checks as type {type_}")

    value = "one"; type_ = int | float
    try: _check_type(value, type_)
    except Exception as err: print(err)
    else: print(f"{repr(value)} checks as type {type_}")

    value = "one"; type_ = bool | str
    try: _check_type(value, type_)
    except Exception as err: print(err)
    else: print(f"{repr(value)} checks as type {type_}")

    try: _check_range(0, 0, 0, include_min = False, include_max = False)
    except Exception as err: print(err)
