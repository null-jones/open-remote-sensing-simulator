# Remove ORSS or free disk space

**At the end:** you know what ORSS keeps on your computer, what is safe to delete, and how to uninstall it.

## Where things are

| What | macOS | Linux | Windows |
|---|---|---|---|
| **Caches** | `~/Library/Caches/orss` | `~/.cache/orss` | `%LOCALAPPDATA%\ORSS\cache` |
| **Data** | `~/Library/Application Support/ORSS` | `~/.local/share/orss` | `%LOCALAPPDATA%\ORSS\data` |
| **Logs** | `~/Library/Logs/ORSS` | `~/.local/state/orss` | `%LOCALAPPDATA%\ORSS\logs` |
| **Workspace** | `~/ORSS` | `~/ORSS` | `%USERPROFILE%\ORSS` |

- **Caches:** saved work and training chips. Safe to delete: the next runs make it again, and take longer.
- **Data:** the data and 3D models ORSS fetched. Safe to delete: they are fetched again.
- **Logs:** safe to delete.
- **Workspace:** your projects, pictures and training sets. Delete it only if you do not want them.

`~` is your home folder. On Linux, `XDG_CACHE_HOME`, `XDG_DATA_HOME` and `XDG_STATE_HOME` move the first three. A `orss run` in a terminal writes to `outputs/` in the folder where you typed it.

## Free disk space

For runs, exports and data sets, press the ⓘ button, then **Disk use**: the largest first, with a delete button for each (`orss disk list` in a terminal). Projects' documents stay.

Then the caches. Stop ORSS first. To see how big they are, on macOS:

```bash
du -sh ~/Library/Caches/orss ~/Library/Application\ Support/ORSS ~/ORSS
```

On Linux use `du -sh ~/.cache/orss ~/.local/share/orss ~/ORSS`. Then delete the cache folder in your file manager, or in a terminal:

```bash
rm -rf ~/Library/Caches/orss
```

(Linux: `rm -rf ~/.cache/orss`.) The chips of training sets are kept in the cache as well as in the set, so this often frees the most. `orss data list` shows the data, and `orss data remove gas-table` (or another name from the list) deletes one set of it.

## Uninstall

1. Stop ORSS: press the ⓘ button at the top right, then **Quit ORSS**.
2. Copy out of the workspace what you want to keep.
3. Delete the folders in the table. The folder of ORSS holds the program, its Python packages, and the `outputs/` and `data/` made there.

ORSS was installed with **mise**, which keeps its own programs and downloads. Remove mise only if nothing else on your computer uses it: `mise implode` does that.

**Next:** [Fix a problem](troubleshooting.md)
