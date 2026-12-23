# Security

## Supported versions

Only the `main` branch is supported. A fix lands there; older commits are not patched.

## Reporting a vulnerability

Report it privately with GitHub's private vulnerability reporting: open the repository's
**Security** tab and choose **Report a vulnerability**. Please do not open a public issue or
pull request for it.

Say what you did, what happened and what an attacker could gain, with the smallest input that
shows it and the commit you used.

Useful to know: ORSS reads documents and data files that may come from someone else (scenes,
sensors, meshes, elevation files, OpenStreetMap extracts, material packs), and `orss serve`
offers an HTTP API and the Web Studio on your own computer. A way for a file or a request to
run code, read or write outside the folders it should, or exhaust the computer despite the
stated limits is in scope.
