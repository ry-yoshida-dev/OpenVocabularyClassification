from collections.abc import Callable, Hashable, MutableMapping, Sequence
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class EmbeddingCache[KeyT: Hashable, ValueT]:
    """
    Cache that keeps one embedding per key for later prompts, and has the missing ones computed.

    Missing keys are computed together in one call. The storage decides how long entries live, e.g. a ``dict`` keeps
    them for the lifetime of the cache, a ``LeastRecentlyUsedMapping`` keeps a bounded number of them and a
    ``WeakKeyDictionary`` drops them together with their key. Values are returned even when the storage evicts them
    while a call stores them.

    Lookups are serialized by a lock, so threads sharing a classifier never corrupt the storage (a
    ``LeastRecentlyUsedMapping`` reorders entries even on reads) and compute each missing key only once.

    Attributes
    ----------
    entries : MutableMapping[KeyT, ValueT]
        Storage of the cached value per key.
    """

    entries: MutableMapping[KeyT, ValueT] = field(repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def get(self, keys: Sequence[KeyT], compute: Callable[[Sequence[KeyT]], Sequence[ValueT]]) -> list[ValueT]:
        """
        Return the value of every key, computing only the keys not cached yet.

        Parameters
        ----------
        keys : Sequence[KeyT]
            Keys to look up.
        compute : Callable[[Sequence[KeyT]], Sequence[ValueT]]
            Computes the values of keys, one per key in order.

        Returns
        -------
        list[ValueT]
            Value of each key, in order.

        Raises
        ------
        ValueError
            If ``compute`` does not return one value per missing key.
        """
        with self._lock:
            values_by_key: dict[KeyT, ValueT] = {}
            missing_keys: list[KeyT] = []
            for key in dict.fromkeys(keys):
                if key in self.entries:
                    values_by_key[key] = self.entries[key]
                else:
                    missing_keys.append(key)
            if missing_keys:
                values: Sequence[ValueT] = compute(missing_keys)
                if len(values) != len(missing_keys):
                    raise ValueError(f"expected {len(missing_keys)} computed values. got {len(values)}")
                computed_values: dict[KeyT, ValueT] = dict(zip(missing_keys, values, strict=True))
                self.entries.update(computed_values)
                values_by_key.update(computed_values)
            return [values_by_key[key] for key in keys]
