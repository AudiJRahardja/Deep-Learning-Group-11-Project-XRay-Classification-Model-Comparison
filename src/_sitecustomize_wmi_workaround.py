# Project-local workaround (see README "Troubleshooting"): the Windows WMI service hung on this machine, and
# Python 3.12's platform module queries WMI (used by torch at import) -> every python start froze.
# Make platform use its non-WMI fallback. Delete this file to undo.
import platform as _p


def _no_wmi(*_a, **_k):
    raise OSError("WMI disabled by project sitecustomize")


_p._wmi_query = _no_wmi
