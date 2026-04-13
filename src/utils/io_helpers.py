"""
Cross-platform encoding-safe I/O utilities for OpenCrowd.

This module ensures consistent UTF-8 encoding across all platforms,
especially addressing Windows GBK/UTF-8 conversion issues.
"""
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Force UTF-8 everywhere
DEFAULT_ENCODING = "utf-8"


def read_text_safe(path: Union[str, Path], encoding: str = DEFAULT_ENCODING) -> str:
    """
    Read text file with explicit UTF-8 encoding.
    
    Args:
        path: File path to read
        encoding: Character encoding (default: utf-8)
        
    Returns:
        File contents as string
        
    Raises:
        FileNotFoundError: If file doesn't exist
        UnicodeDecodeError: If file contains invalid characters
    """
    return Path(path).read_text(encoding=encoding)


def write_text_safe(
    path: Union[str, Path], 
    content: str, 
    encoding: str = DEFAULT_ENCODING,
    mkdir_parents: bool = True
) -> None:
    """
    Write text file with explicit UTF-8 encoding.
    
    Args:
        path: File path to write
        content: Text content to write
        encoding: Character encoding (default: utf-8)
        mkdir_parents: Create parent directories if needed
    """
    path_obj = Path(path)
    if mkdir_parents:
        path_obj.parent.mkdir(parents=True, exist_ok=True)
    path_obj.write_text(content, encoding=encoding)


def read_json_safe(path: Union[str, Path], encoding: str = DEFAULT_ENCODING) -> Any:
    """
    Read JSON file with UTF-8 encoding.
    
    Args:
        path: JSON file path
        encoding: Character encoding
        
    Returns:
        Parsed JSON data
    """
    import json
    content = read_text_safe(path, encoding)
    return json.loads(content)


def write_json_safe(
    path: Union[str, Path], 
    data: Any, 
    encoding: str = DEFAULT_ENCODING,
    indent: int = 2,
    ensure_ascii: bool = False
) -> None:
    """
    Write JSON file with UTF-8 encoding.
    
    Args:
        path: JSON file path
        data: Data to serialize
        encoding: Character encoding
        indent: JSON indentation level
        ensure_ascii: Escape non-ASCII characters (set False for UTF-8)
    """
    import json
    content = json.dumps(data, indent=indent, ensure_ascii=ensure_ascii)
    write_text_safe(path, content, encoding)


def subprocess_run_utf8(
    *args, 
    encoding: str = DEFAULT_ENCODING,
    errors: str = 'replace',
    **kwargs
) -> subprocess.CompletedProcess:
    """
    Run subprocess with UTF-8 encoding for stdout/stderr.
    
    This prevents garbled text on Windows where default encoding is often cp936 (GBK).
    
    Args:
        *args: Arguments to pass to subprocess.run()
        encoding: Character encoding for stdout/stderr
        errors: Error handling strategy ('strict', 'replace', 'ignore')
        **kwargs: Additional arguments for subprocess.run()
        
    Returns:
        CompletedProcess instance with decoded output
        
    Example:
        >>> result = subprocess_run_utf8(['python', 'script.py'], capture_output=True)
        >>> print(result.stdout)  # Properly decoded UTF-8
    """
    # Set encoding for text mode
    kwargs.setdefault('encoding', encoding)
    kwargs.setdefault('errors', errors)
    
    # On Windows, ensure we're not using legacy console encoding
    if sys.platform == 'win32':
        # Force UTF-8 mode if available (Python 3.7+)
        env = kwargs.get('env', None)
        if env is None:
            env = dict(os.environ)
            kwargs['env'] = env
        
        env['PYTHONIOENCODING'] = encoding
        env['PYTHONUTF8'] = '1'
    
    return subprocess.run(*args, **kwargs)


def decode_bytes_safe(data: bytes, encoding: str = DEFAULT_ENCODING) -> str:
    """
    Safely decode bytes to string with fallback encodings.
    
    Tries multiple encodings in order: specified encoding → utf-8 → latin-1 (never fails)
    
    Args:
        data: Bytes to decode
        encoding: Primary encoding to try first
        
    Returns:
        Decoded string
    """
    # Try primary encoding
    try:
        return data.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        pass
    
    # Try UTF-8
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        pass
    
    # Fallback to latin-1 (always succeeds, but may produce garbage)
    return data.decode('latin-1', errors='replace')


def setup_utf8_environment() -> None:
    """
    Configure environment variables to enforce UTF-8 mode globally.
    
    Call this at application startup to ensure all I/O uses UTF-8.
    """
    import os
    
    # Python 3.7+ UTF-8 mode
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    
    # On Windows, set console code page to UTF-8 if possible
    if sys.platform == 'win32':
        try:
            # chcp 65001 sets console to UTF-8
            subprocess.run(['chcp', '65001'], check=False, capture_output=True)
        except Exception:
            pass  # Ignore failures (may not have permission)


# Auto-setup on import (can be disabled by setting OPEN_CROWD_NO_AUTO_UTF8=1)
if not os.environ.get('OPEN_CROWD_NO_AUTO_UTF8'):
    try:
        setup_utf8_environment()
    except Exception:
        pass  # Don't crash if setup fails
