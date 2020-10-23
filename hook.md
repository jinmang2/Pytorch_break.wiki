## Dependencies
```python
from __future__ import absolute_import, division, print_function, unicode_literals
from collections import OrderedDict
import weakref
import warnings
```

## Functions
- `unserializable_hook(f)`
    ```python
    def unserializable_hook(f):
        """
        Decorator which marks a function as an unserializable hook.
        This suppresses warnings that would otherwise arise if you attempt
        to serialize a tensor that has a hook.
        """
        f.__torch_unserializable__ = True
        return f
    ```
- `warn_if_has_hooks(tensor)`
    ```python
    def warn_if_has_hooks(tensor):
        if tensor._backward_hooks:
            for k in tensor._backward_hooks:
                hook = tensor._backward_hooks[k]
                if not hasattr(k, "__torch_unserializable__"):
                    warnings.warn("backward hook {} on tensor will not be "
                                  "serialized.  If this is expected, you can "
                                  "decorate the function with @torch.utils.hooks.unserializable_hook "
                                  "to suppress this warning".format(repr(hook)))
    ```

## Objects

## Analyze
- serialize가 정확히 무얼 하는건진 모르겠지만, C++, Java와 호환?할 때 문제가 있는 부분인 것 같다
- 하여 이를 방지해주기 위해 hook 함수가 Module에 있을 시 경고 메세지를 띄워주는 것으로 보인다.
- `unserializable_hook` 함수는 데코레이터로 hook fn