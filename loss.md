
link: https://pytorch.org/docs/stable/nn.html#loss-functions

## Dependencies
```python
import warnings

from torch.nn.module import Module
from torch.nn import functional as F
from torch.nn import _reduction as _Reduction

from torch import Tensor
from typing import Optional
```

## Basic Object

```python
class _Loss(Module):
    reduction: str
    
    def __init__(self, size_average=None, reduce=None, reduction:str='mean') -> None:
        super(_Loss, self).__init__()
        if size_average is not None or reduce is not None:
            # size_average, reduce 인자는 depreciate
            # 인자 값에 따라 'mean', 'sum', 'none'을 할당
            self.reduction = _Reduction.legacy_get_string(size_average, reduce)
        else:
            self.reduction = reduction


class _WeightedLoss(_Loss):
    
    def __init__(
        self,
        weight: Optional[Tensor] = None,
        size_average=None,
        reduce=None,
        reduction:str = 'mean',
    ) -> None:
        super(_WeightedLoss, self).__init__(size_average, reduce, reduction)
        # 입력된 가중치를 `self._buffer`에 기록 (Module의 메서드)
        # persistent=True, `self._non_persistent_buffers_set`에서 discard
        self.register_buffer('weight', weight)
```

- `_WeightedLoss`는 입력된 가중치를 `Module`의 buffer에 등록시켜주는 기능만 추가한 객체

## Another objects
전부 아래와 같은 형식으로 구현되어 있다.
```python
class CustomLoss(_Loss): # _WeightedLoss를 상속받거나 다른 Loss객체를 상속
    
    __constants__ = ['example']
    example: str
        
    def __init__(self, ..., size_average=None, reduce=None, reduction:str='mean'):
        super().__init__(size_average, reduce, reduction)
        # 초기화 시 인자를 저장 혹은 weight의 dimension 체크 등
        # ``_Loss``를 상속받고 weight, pos_weight를 buffer에 등록하는 경우도
    
    # 결국 Loss도 Module의 child이기 때문에 forward만 구현해주면 된다
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # `torch.nn.functional`에서 정의된 C-base 함수를 사용한다.
        # 만일 직접 loss function을 제작해야 한다면 여기에 직접 코드를 작성하면 된다.
        return
```

## How to use?
- 위의 객체 분석에도 쓰여있듯, 결국 Loss function 객체도 `nn.Module`
- `self.__init__()`과 `self.forward()`를 구현하면 된다.
- 실제 torch에서 제공하는 loss들은 `torch.nn.functional`에서 정의된 연산을 `self.forward()`에서 처리한다.