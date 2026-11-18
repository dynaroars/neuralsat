import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4
from neuralsat.common.discovery import discover


class DiscoveryTests(unittest.TestCase):
    # Group regression checks for discovery behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        self.directory = TemporaryDirectory()
        self.package = 'extension_'+uuid4().hex
        self.root = Path(self.directory.name)/self.package
        self.root.mkdir()
        self.initializer = "from neuralsat.common.registry import Registry\nentries = Registry('extension')\n"
        (self.root/'__init__.py').write_text(self.initializer)
        (self.root/'operations').mkdir()
        (self.root/'operations/__init__.py').touch()
        sys.path.insert(0, self.directory.name)
        self.addCleanup(self.__cleanup)

    def __cleanup(self):
        # Remove temporary discovery modules and restore their import state after the test.
        sys.path.remove(self.directory.name)
        for name in tuple(sys.modules):
            if name == self.package or name.startswith(self.package+'.'):
                del sys.modules[name]
        self.directory.cleanup()

    def test_new_file_is_discovered_without_editing_package_exports(self):
        # Check new file is discovered without editing package exports.
        (self.root/'operations/added.py').write_text(
            "from .. import entries\n\n@entries.register('increment')\ndef increment(value):\n    return value+1\n")
        discover(self.package+'.operations')
        entries = importlib.import_module(self.package).entries
        self.assertEqual(entries.resolve('increment')(4), 5)
        self.assertEqual((self.root/'__init__.py').read_text(), self.initializer)

    def test_broken_extension_is_not_silently_skipped(self):
        # Check broken extension is not silently skipped.
        (self.root/'operations/broken.py').write_text("raise RuntimeError('broken extension')\n")
        with self.assertRaisesRegex(RuntimeError, 'broken extension'):
            discover(self.package+'.operations')
