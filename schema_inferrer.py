"""
Backward-compatibility shim.

The core engine has moved to the schemainfer_ai package.
Import from schemainfer_ai instead of this module.
"""
from schemainfer_ai.schema_inferrer import *  # noqa: F401, F403
from schemainfer_ai.schema_inferrer import (  # noqa: F401
    _infer_column_type,
    _mock_enhance,
    _filename_to_table_name,
    _map_type_to_dialect,
    _SUPPORTED_DIALECTS,
    MOCK_MODE,
)
