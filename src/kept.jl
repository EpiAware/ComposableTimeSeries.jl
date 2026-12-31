# Parts of a block that follow from constants alone, kept so that a model that
# builds the block again on each call finds them ready.

# Values `V` for keys `K`, the last `limit` of them. The entries are never
# changed: a new value makes a new vector, so a thread reads either the old one
# or the new one, both whole. Two threads that add a value at once can lose one
# of them, which is then made again.
mutable struct _Kept{K, V}
    const limit::Int
    @atomic entries::Vector{Pair{K, V}}
end
_Kept{K, V}(; limit = 16) where {K, V} = _Kept{K, V}(limit, Pair{K, V}[])

# The value kept for `key`, or `make()`, which is then kept.
function _keep(make, kept::_Kept, key)
    entries = @atomic :acquire kept.entries
    for (k, value) in entries
        isequal(k, key) && return value
    end
    value = make()
    first_kept = max(1, length(entries) - kept.limit + 2)
    @atomic :release kept.entries = [entries[first_kept:end]; key => value]
    return value
end
