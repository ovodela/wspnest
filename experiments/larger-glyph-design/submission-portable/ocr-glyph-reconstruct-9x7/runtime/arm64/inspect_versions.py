"""Print only package/CLI version metadata; never inspect process args or env."""
import importlib.metadata as metadata
import json
import platform
import subprocess

names = ["numpy", "scipy", "torch", "filelock", "typing_extensions", "sympy",
         "networkx", "Jinja2", "fsspec", "setuptools", "mpmath", "MarkupSafe", "pip", "uv"]
versions = {}
for name in names:
    try:
        versions[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        versions[name] = None
result = {"python": platform.python_version(), "architecture": platform.machine(), "packages": versions}
for name in ["node", "npm", "claude", "codex"]:
    try:
        result[name] = subprocess.check_output([name, "--version"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        result[name] = None
result["os"] = {key: value for key, value in platform.freedesktop_os_release().items()
                if key in ["ID", "VERSION_ID", "VERSION_CODENAME"]}
packages = ["ca-certificates", "curl", "git", "xz-utils", "nodejs", "npm", "tmux", "asciinema"]
result["system_packages"] = {}
for name in packages:
    try:
        result["system_packages"][name] = subprocess.check_output(
            ["dpkg-query", "-W", "-f=${Version}", name], text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        result["system_packages"][name] = None
print(json.dumps(result, indent=2, sort_keys=True))
