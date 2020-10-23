## Dependencies
```python
import builtins
import collections.abc
import io
import math
import sys
import types
import queue  # noqa: F401
```

## variables
```python
inf = math.inf
nan = math.nan
string_classes = (str, bytes)
int_classes = int
FileNotFoundError = builtins.FileNotFoundError
StringIO = io.StringIO
container_abcs = collections.abc
PY3 = sys.version_info[0] == 3
PY37 = sys.version_info[0] == 3 and sys.version_info[1] >= 7
```

## Components
- `with_metaclass(meta, *bases)` license: six
    - [Understand with metacalss](https://stackoverflow.com/questions/18513821/python-metaclass-understanding-the-with-metaclass)
    - 메타 클래스를 정의!

    ```python
    def with_metaclass(meta, *bases):
        """Create a base class with a metaclass."""
        # This requires a bit of explanation: the basic idea is to make a dummy
        # metaclass for one level of class instantiation that replaces itself with
        # the actual metaclass.
        class metaclass(meta):

            def __new__(cls, name, this_bases, d):
                return meta(name, bases, d)
        return type.__new__(metaclass, 'temporary_class', (), {})
    ```

- `raise_from(value, from_value)` license: six

    ```python
    def raise_from(value, from_value):
        try:
            raise value from from_value
        finally:
            value = None
    ```

- `get_function_from_type(cls, name)` license: six

    ```python
    # Gets a function from the name of a method on a type
    def get_function_from_type(cls, name):
        return getattr(cls, name, None)
    ```

- `istuple(obj)` license: pytorch

    ```python
    def istuple(obj):
        # Usually instances of PyStructSequence is also an instance of tuple
        # but in some py2 environment it is not, so we have to manually check
        # the name of the type to determine if it is a namedtupled returned
        # by a pytorch operator.
        t = type(obj)
        return isinstance(obj, tuple) or t.__module__ == 'torch.return_types'
    ```

- `bind_method(fn, obj, obj_type)` license: pytorch

    ```python
    def bind_method(fn, obj, obj_type):
        return types.MethodType(fn, obj)
    ```

## How to use?
- autograd의 Function의 복잡한 상속관계 클래스들을 쉽게 만들어주기 위해
- metaclass를 사용!
- 위의 세 함수는 six의 license
- 그리고 아래 두 함수는 직접 타이핑한 함수라고 한다.
- 즉, 토치에 라이센스가 있음