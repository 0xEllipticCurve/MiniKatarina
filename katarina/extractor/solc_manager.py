# katarina/extractor/solc_manager.py
"""
solc_manager.py
Utilities to detect pragma and ensure appropriate solc versions are available
via py-solc-x (solcx). Exposes:
 - parse_pragmas(source_str) -> List[str]
 - pick_candidates_from_pragmas(pragmas) -> List[str]
 - ensure_solc_installed(version) -> bool
 - get_solc_executable(version) -> Optional[str]
 - solc_supports_paths(version) -> bool
"""

from pathlib import Path
import re
import logging

logger = logging.getLogger("solc_manager")
_PRAGMA_RE = re.compile(r"pragma\s+solidity\s+([^;]+);", re.IGNORECASE)

# recommended versions: flexible but stable
SOLC_RECOMMEND = {
    8: ["0.8.26", "0.8.25", "0.8.24"],
    7: ["0.7.6", "0.7.4"],
    6: ["0.6.12", "0.6.10"],
    5: ["0.5.17", "0.5.16"],
    4: ["0.4.26", "0.4.25"],
}
FALLBACK_LIST = []
for m in sorted(SOLC_RECOMMEND.keys(), reverse=True):
    FALLBACK_LIST.extend(SOLC_RECOMMEND[m])

try:
    import solcx
except Exception:
    solcx = None
    logger.warning("py-solc-x (solcx) not available; solc install features disabled.")


def parse_pragmas(source: str):
    return [m.strip() for m in _PRAGMA_RE.findall(source)]


def pick_candidates_from_pragmas(pragmas):
    seen = set()
    candidates = []
    for p in pragmas:
        # pinned x.y.z
        m = re.search(r"(\d+\.\d+\.\d+)", p)
        if m:
            v = m.group(1)
            if v not in seen:
                candidates.append(v); seen.add(v)
            try:
                maj = int(v.split(".")[0])
            except Exception:
                maj = None
            if maj and maj in SOLC_RECOMMEND:
                for r in SOLC_RECOMMEND[maj]:
                    if r not in seen:
                        candidates.append(r); seen.add(r)
        else:
            m2 = re.search(r"(\d+)\.(\d+)", p)
            if m2:
                maj = int(m2.group(1))
                recs = SOLC_RECOMMEND.get(maj, [])
                for r in recs:
                    if r not in seen:
                        candidates.append(r); seen.add(r)
    for r in FALLBACK_LIST:
        if r not in seen:
            candidates.append(r); seen.add(r)
    if not candidates:
        return FALLBACK_LIST.copy()
    return candidates


def ensure_solc_installed(version: str) -> bool:
    if solcx is None:
        logger.warning("solcx unavailable: cannot install solc versions programmatically.")
        return False
    try:
        installed = [str(v) for v in solcx.get_installed_solc_versions()]
    except Exception:
        installed = []
    if version in installed:
        return True
    logger.info("Installing solc %s via solcx...", version)
    try:
        solcx.install_solc(version)
        return True
    except Exception as e:
        logger.warning("solcx.install_solc(%s) failed: %s", version, e)
        return False


def get_solc_executable(version: str):
    if solcx is None:
        return None
    try:
        exe = solcx.get_executable(version)
        if isinstance(exe, (list, tuple)):
            exe = exe[0]
        return str(exe)
    except Exception:
        alt = Path.home() / ".solcx" / f"solc-v{version}" / "bin" / "solc"
        if alt.exists():
            return str(alt)
        return None


def solc_supports_paths(version: str) -> bool:
    try:
        maj = int(version.split(".")[0])
        return maj >= 5
    except Exception:
        return True

