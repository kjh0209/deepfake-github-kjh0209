class Box(dict):
    """
    매우 단순한 python-box 대체품: dict를 attribute로 접근 가능하게만 해줍니다.
    """
    def __init__(self, obj=None, **kwargs):
        super().__init__()
        if obj is None:
            obj = {}
        if isinstance(obj, dict):
            for k, v in obj.items():
                self[k] = self._wrap(v)
        else:
            raise TypeError("Box expects a dict")
        for k, v in kwargs.items():
            self[k] = self._wrap(v)
        self.__dict__ = self

    def _wrap(self, v):
        if isinstance(v, dict):
            return Box(v)
        if isinstance(v, list):
            return [self._wrap(x) for x in v]
        return v

    def to_dict(self):
        def _unwrap(x):
            if isinstance(x, Box):
                return {k: _unwrap(v) for k, v in x.items()}
            if isinstance(x, list):
                return [_unwrap(i) for i in x]
            return x
        return _unwrap(self)