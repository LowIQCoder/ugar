from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from pyarrow import ipc, parquet, table

from datasets.benchmarks import ARCHIVE_DATASET, archive_directory, archive_tables
from datasets.official import official_path


class DatasetLayoutTest(TestCase):
    def test_extracts_download_then_reads_arrow_without_network(self) -> None:
        dataset = table({"task_id": ["sample"]})
        buffers = BytesIO()
        with ipc.new_stream(buffers, dataset.schema) as stream:
            stream.write_table(dataset)
        archive_bytes = BytesIO()
        source = f"Datasets/data/{ARCHIVE_DATASET}"
        with ZipFile(archive_bytes, "w") as archive:
            archive.writestr(f"{source}/dataset_dict.json", "{}")
            for split in ("train", "val", "test"):
                archive.writestr(
                    f"{source}/{split}/data-00000-of-00001.arrow",
                    buffers.getvalue(),
                )

        with TemporaryDirectory() as temp:
            root = Path(temp) / "data" / "archive" / "fixture"
            with (
                patch("datasets.benchmarks.__file__", str(Path(temp) / "benchmarks.py")),
                patch("datasets.benchmarks.ARCHIVE_DIR", root),
                patch("datasets.benchmarks.CACHE", root.parent),
                patch(
                    "datasets.benchmarks.urlopen",
                    return_value=BytesIO(archive_bytes.getvalue()),
                ) as download,
            ):
                self.assertEqual(archive_directory(), root)
                self.assertEqual([part.to_pylist() for part in archive_tables()], [
                    dataset.to_pylist(), dataset.to_pylist(), dataset.to_pylist(),
                ])
                download.assert_called_once()
                self.assertEqual(list(root.parent.iterdir()), [root])
                self.assertFalse(list(root.rglob("*.zip")))

    def test_official_download_preserves_schema_and_stores_uncompressed(self) -> None:
        data = table({
            "task_id": [12, 29],
            "test_list": [["assert solution(0) == 0"], ["assert solution(1) == 1"]],
        })
        with TemporaryDirectory() as temp:
            root = Path(temp)
            download = root / "source.parquet"
            parquet.write_table(data, download, use_compliant_nested_type=False)
            with (
                patch("datasets.official.__file__", str(root / "official.py")),
                patch("datasets.official.OFFICIAL_DIR", root / "data" / "official"),
                patch("datasets.official.hf_hub_download", return_value=download) as fetch,
            ):
                stored = official_path("mbpp")
                self.assertEqual(stored.parent, root / "data" / "official")
                self.assertEqual(official_path("mbpp"), stored)
                fetch.assert_called_once()
            self.assertTrue(parquet.read_table(stored).equals(data, check_metadata=True))
            metadata = parquet.ParquetFile(stored).metadata
            for index in range(metadata.num_columns):
                self.assertEqual(
                    metadata.row_group(0).column(index).compression, "UNCOMPRESSED",
                )
