# What is `Function` in Pytorch??

- `torch.autograd.function.py`에서 정의한 class

## Docs의 설명
- 연산 이력을 기록하고 미분 연산을 위한 수식을 정의
- Tensor에서 일어나는 모든 연산은 새로운 `Function` 객체를 생성한다고 함.
- 이는 [방향성 비순환 그래프(DAG; Directed Acyclic Graph)](http://wiki.hash.kr/index.php/%EB%B0%A9%ED%96%A5%EC%84%B1_%EB%B9%84%EC%88%9C%ED%99%98_%EA%B7%B8%EB%9E%98%ED%94%84) 형식으로 유지됨
    - edges: data dependencies (input <- output)
- `backward()`가 호출되면 각 `Function` 객체의 `self.backward()` 메서드를 호출하여 그래프가 위상 순서(topological ordering)대로 처리됨. 그리고 그 다음 `Function`들에 반환받은 gradient를 전달
- 유저가 `Function` 객체를 상속받은 subclass를 정의하여 새로운 연산을 정의할 수 있다.

## 객체 코드

```python
import torch
import torch._C as _C
import torch.utils.hooks import hooks
from torch._six import with_metaclass # is same to `six` in python default library
import functools
import warnings
from collections import OrderedDict
from typing import Any


class Function(with_metaclass(FunctionMeta, _C._FunctionBase, _ContextMethodMixin, _HookMixin)):

    def __call__(self, *args, **kwargs):
        raise RuntimeError

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        raise NotImplementedError
)
```

아래 세 가지를 중점적으로 본다.
- 상속받은 class들은 무얼 위한 것들인가?
- `forward`, `backward`에 뭘 구현하는지, `_C._FunctionBase`와 어떻게 호환되는지
- 인자로 무엇이 들어가는가

### 상속받은 class들

#### What is `metaclass`??
- [Introduction to Python Metaclasses](https://www.datacamp.com/community/tutorials/python-metaclasses)

```python
def with_metaclass(meta, *bases):
    """Create a base class with a metaclass"""
    class metaclass(meta):

        def __new__(cls, name, this_bases, d):
            return meta(name, bases, d)
    return type.__new__(metaclass, 'temporary_class', (), {})
```