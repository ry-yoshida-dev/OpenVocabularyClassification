import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from io import TextIOWrapper
from pathlib import Path
from typing import ClassVar, TextIO

from image_container import HighBitDepth, ImageExtension, ImageFormat, ImageIterator
from image_encoding import EncoderBackend, EncoderSettings, FeatureSettings
from inference_engine import (
    Device,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TensorRTOptions,
    TritonProtocol,
)
from model_downloader import WeightsSettings
from PIL import Image

from ..aggregation import AggregationMethod, AggregationStep, AggregationTiming, AggregationUnit, PromptAggregation
from ..classifier import OpenVocabularyClassifier
from ..classifier_loader import load_classifier
from ..image_tiler import ImageTiler
from ..preset_loader import CLASSIFIER_PRESETS
from ..prompt import Prompt, PromptQuery, TextQuery, VisualQuery, VisualReference
from ..results import Classification, ClassificationRecord
from ..settings import ClassifierSettings
from .output_format import OutputFormat


class ClassifyCommand:
    """
    Command line classifying image files and directories into the classes given as arguments.

    Settings come from a packaged preset (``--preset clip/openai_vit_b16``), a YAML file in the preset format
    (``--config``) or a backend and weights (``--backend``, ``--weights``); the options after them override single
    settings. ``--aggregation`` takes steps as ``unit:timing:method``, or ``none``; ``--runtime onnx`` and
    ``--runtime triton`` run a directory written by ``image_encoding.EncoderExporter``, given as ``--weights``, the
    latter on a Triton server. A class written as ``name:query,query`` (e.g. ``dog:dog,puppy``) is queried by each query
    and reported as ``name``; a query ``@path`` is a visual query whose references are the image file or the images of
    the directory at ``path`` (e.g. ``mug:@refs/mug``). A class given more than once collects the queries of every
    argument. Images are read one mini-batch at a time, upright as their EXIF orientation says; files that cannot be
    decoded are reported on the error stream and skipped. Invalid arguments are reported before the model is loaded.

    Installed as the ``open-vocabulary-classify`` script.
    """

    CLASS_QUERY_SEPARATOR: ClassVar[str] = ":"
    QUERY_SEPARATOR: ClassVar[str] = ","
    VISUAL_QUERY_PREFIX: ClassVar[str] = "@"
    STEP_SEPARATOR: ClassVar[str] = ":"
    NO_AGGREGATION: ClassVar[str] = "none"
    DEFAULT_TEMPLATES: ClassVar[tuple[str, ...]] = ("a photo of a {}.",)

    @classmethod
    def main(cls, arguments: Sequence[str] | None = None) -> None:
        """
        Run the command, printing results to standard output and warnings to standard error.

        Parameters
        ----------
        arguments : Sequence[str] | None
            Command-line arguments without the program name; ``None`` reads ``sys.argv``.
        """
        output: TextIO = sys.stdout
        if isinstance(sys.stdout, TextIOWrapper):
            # A file name the terminal cannot show must not end the run.
            sys.stdout.reconfigure(errors="backslashreplace")
        cls.run(sys.argv[1:] if arguments is None else arguments, output, sys.stderr)

    @classmethod
    def run(cls, arguments: Sequence[str], output: TextIO, warnings: TextIO) -> None:
        """
        Parse the arguments, classify every image and write the classes of each one.

        Parameters
        ----------
        arguments : Sequence[str]
            Command-line arguments without the program name.
        output : TextIO
            Stream the results are written to.
        warnings : TextIO
            Stream skipped image files are reported on.

        Raises
        ------
        SystemExit
            If the arguments are invalid, e.g. a missing path, an unknown preset or invalid settings.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(arguments)
        if namespace.list_presets:
            output.write("\n".join(CLASSIFIER_PRESETS.names()) + "\n")
            return
        cls._validate_arguments(parser, namespace)
        try:
            images: ImageIterator = cls._images(namespace.images, namespace.recursive, warnings)
            prompt: Prompt = cls.parse_prompt(namespace.classes)
            tiler: ImageTiler | None = None if namespace.tile_grid is None else ImageTiler(namespace.tile_grid)
            if tiler is not None and namespace.tile_overlap is not None:
                tiler = replace(tiler, overlap_ratio=namespace.tile_overlap)
            settings: ClassifierSettings = cls._settings(parser, namespace)
        except (OSError, KeyError, TypeError, ValueError, Image.DecompressionBombError) as error:
            # A KeyError quotes its message; the first argument of an OSError is its number.
            parser.error(str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error))
        classifier: OpenVocabularyClassifier = load_classifier(settings)
        output_format: OutputFormat = namespace.format
        for result in classifier.iter_classify_images((image.to_PIL() for image in images), prompt, tiler):
            classifications: tuple[Classification, ...] = (
                result.top_k(namespace.top_k)
                if namespace.threshold is None
                else result.filter_by_score(namespace.threshold)[: namespace.top_k]
            )
            output.write(cls._format(images.pending_paths.popleft(), classifications, output_format))
            output.flush()
        if images.skipped:
            warnings.write(f"skipped {len(images.skipped)} of {len(images)} image files.\n")

    @classmethod
    def parse_prompt(cls, class_arguments: Sequence[str]) -> Prompt:
        """
        Build a prompt from ``name`` or ``name:query,query`` arguments.

        Parameters
        ----------
        class_arguments : Sequence[str]
            Command-line class arguments; a query ``@path`` names reference images.

        Returns
        -------
        Prompt
            Classes named ``name``, each queried by its listed queries or by its name.

        Raises
        ------
        FileNotFoundError
            If a reference path does not exist or holds no image.
        OSError
            If a reference image cannot be read.
        ValueError
            If a class name, query or reference path is blank, or a name or query is repeated.
        """
        class_queries: dict[str, list[PromptQuery]] = {}
        for argument in class_arguments:
            class_name, _, query_list = argument.partition(cls.CLASS_QUERY_SEPARATOR)
            stripped_name: str = class_name.strip()
            query_arguments: list[str] = query_list.split(cls.QUERY_SEPARATOR) if query_list else [stripped_name]
            class_queries.setdefault(stripped_name, []).extend(cls._parse_query(query) for query in query_arguments)
        return Prompt(class_queries)

    @classmethod
    def _parse_query(cls, query_argument: str) -> PromptQuery:
        stripped_query: str = query_argument.strip()
        if not stripped_query.startswith(cls.VISUAL_QUERY_PREFIX):
            return TextQuery(stripped_query)
        path: str = stripped_query.removeprefix(cls.VISUAL_QUERY_PREFIX).strip()
        if not path:
            raise ValueError(f"{cls.VISUAL_QUERY_PREFIX} needs the path of a reference image or directory after it.")
        references: ImageIterator = cls._images([path], False)
        return VisualQuery(tuple(VisualReference(image.to_PIL()) for image in references))

    @classmethod
    def _images(cls, paths: Sequence[str], is_recursive: bool, warnings: TextIO | None = None) -> ImageIterator:
        """
        Read the images of files and directories, as the classifier converts them to RGB.

        Parameters
        ----------
        paths : Sequence[str]
            Image files and directories.
        is_recursive : bool
            Whether directories are searched with their sub-directories.
        warnings : TextIO | None
            Stream files that cannot be read are reported on before they are skipped; None raises instead.

        Returns
        -------
        ImageIterator
            Images in path order, read while they are consumed.
        """
        directory_extensions: tuple[ImageExtension, ...] = (
            ImageExtension.JPG,
            ImageExtension.JPEG,
            ImageExtension.PNG,
            ImageExtension.BMP,
            ImageExtension.WEBP,
            ImageExtension.GIF,
            ImageExtension.TIFF,
        )
        return ImageIterator(
            image_format=ImageFormat.PIL,
            paths=ImageIterator.find_paths(paths, is_recursive=is_recursive, extensions=directory_extensions),
            background=OpenVocabularyClassifier.TRANSPARENCY_BACKGROUND,
            high_bit_depth=HighBitDepth.STRETCH,
            is_unreadable_skipped=warnings is not None,
            warnings=warnings,
        )

    @staticmethod
    def _validate_arguments(parser: argparse.ArgumentParser, namespace: argparse.Namespace) -> None:
        if not namespace.images or not namespace.classes:
            parser.error("images and --classes are required.")
        if namespace.top_k <= 0:
            parser.error(f"--top-k must be positive. got {namespace.top_k}")
        if namespace.threshold is not None and not 0.0 <= namespace.threshold <= 1.0:
            parser.error(f"--threshold must be in [0, 1]. got {namespace.threshold}")
        if namespace.backend is not None and namespace.weights is None:
            parser.error("--backend only applies to --weights; a preset or config file names its own backend.")
        if namespace.tile_overlap is not None and namespace.tile_grid is None:
            parser.error("--tile-overlap only applies to --tile-grid.")

    @classmethod
    def _parser(cls) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="open-vocabulary-classify",
            description="Classify images into classes given as text or reference images.",
        )
        parser.add_argument("images", nargs="*", help="image files or directories")
        parser.add_argument(
            "--classes", nargs="+", help="class names, or name:query,query; a query @path uses reference images"
        )
        parser.add_argument("--recursive", action="store_true", help="search sub-directories too")
        parser.add_argument("--preset", help="packaged preset as backend/name, e.g. clip/openai_vit_b16")
        parser.add_argument("--config", type=Path, help="YAML file in the preset format")
        parser.add_argument("--weights", help="Hugging Face Hub model id or local checkpoint; needs --backend")
        parser.add_argument("--backend", type=EncoderBackend, choices=[EncoderBackend.CLIP, EncoderBackend.SIGLIP])
        parser.add_argument(
            "--patch-mean",
            action=argparse.BooleanOptionalAction,
            help="embed images by the mean of their patch tokens instead of the pooling the model was trained with",
        )
        parser.add_argument(
            "--letterbox",
            action=argparse.BooleanOptionalAction,
            help="pad images to a square, so that the whole image is seen undistorted (default)",
        )
        parser.add_argument("--templates", nargs="+", help="text templates with one {} each")
        parser.add_argument(
            "--aggregation",
            nargs="+",
            help="aggregation steps as unit:timing:method, e.g. template:embedding:mean prompt:similarity:max, or none",
        )
        parser.add_argument("--batch-size", type=int)
        parser.add_argument(
            "--runtime",
            type=RuntimeKind,
            choices=list(RuntimeKind),
            help="onnx runs an exported directory (--weights) in ONNX Runtime, triton on a Triton server",
        )
        parser.add_argument("--device", type=Device, choices=list(Device))
        parser.add_argument("--precision", type=Precision, choices=list(Precision))
        parser.add_argument(
            "--onnx-accelerator",
            type=OnnxAccelerator,
            choices=list(OnnxAccelerator),
            help="ONNX Runtime accelerator, which must suit --device; auto follows the device",
        )
        parser.add_argument(
            "--tensorrt-fp16",
            action="store_true",
            default=None,
            help="let TensorRT run layers in float16 (--onnx-accelerator tensorrt)",
        )
        parser.add_argument(
            "--tensorrt-engine-cache", type=Path, help="directory to save and reuse TensorRT engines in"
        )
        parser.add_argument("--triton-url", help="host:port of the Triton server, e.g. localhost:8001 for gRPC")
        parser.add_argument("--triton-protocol", type=TritonProtocol, choices=list(TritonProtocol))
        parser.add_argument("--tile-grid", type=int, help="also classify a grid of this many tiles per side")
        parser.add_argument("--tile-overlap", type=float, help="overlap ratio of neighboring tiles; needs --tile-grid")
        parser.add_argument("--top-k", type=int, default=3, help="maximum number of classes printed per image")
        parser.add_argument("--threshold", type=float, help="print only classes scoring at least this")
        parser.add_argument("--format", type=OutputFormat, choices=list(OutputFormat), default=OutputFormat.TEXT)
        parser.add_argument("--list-presets", action="store_true", help="print the packaged presets and exit")
        return parser

    @classmethod
    def _settings(cls, parser: argparse.ArgumentParser, namespace: argparse.Namespace) -> ClassifierSettings:
        sources: list[object] = [namespace.preset, namespace.config, namespace.weights]
        if sum(source is not None for source in sources) != 1:
            parser.error("exactly one of --preset, --config or --weights is required.")
        base: ClassifierSettings
        if namespace.preset is not None:
            base = CLASSIFIER_PRESETS.load(namespace.preset)
        elif namespace.config is not None:
            base = CLASSIFIER_PRESETS.load_file(namespace.config)
        else:
            if namespace.backend is None:
                parser.error("--weights needs --backend.")
            base = ClassifierSettings(
                encoder=EncoderSettings(
                    backend=namespace.backend,
                    weights=WeightsSettings(name=namespace.weights, is_pickle_allowed=True),
                    features=FeatureSettings(is_local_included=False),
                ),
                text_templates=cls.DEFAULT_TEMPLATES,
            )
        features: FeatureSettings = base.encoder.features
        if namespace.patch_mean is not None:
            features = replace(features, is_patch_mean_embedded=namespace.patch_mean)
        execution: RuntimeSettings = base.encoder.execution
        return replace(
            base,
            encoder=replace(
                base.encoder,
                features=features,
                execution=replace(
                    execution,
                    batch_size=execution.batch_size if namespace.batch_size is None else namespace.batch_size,
                    runtime=execution.runtime if namespace.runtime is None else namespace.runtime,
                    device=execution.device if namespace.device is None else namespace.device,
                    precision=execution.precision if namespace.precision is None else namespace.precision,
                    onnx_runtime=cls._onnx_runtime(execution.onnx_runtime, namespace),
                    triton_url=execution.triton_url if namespace.triton_url is None else namespace.triton_url,
                    triton_protocol=execution.triton_protocol
                    if namespace.triton_protocol is None
                    else namespace.triton_protocol,
                ),
            ),
            is_letterboxed=base.is_letterboxed if namespace.letterbox is None else namespace.letterbox,
            text_templates=base.text_templates if namespace.templates is None else tuple(namespace.templates),
            aggregation=base.aggregation
            if namespace.aggregation is None
            else cls._aggregation(parser, namespace.aggregation),
        )

    @staticmethod
    def _onnx_runtime(base: OnnxRuntimeOptions, namespace: argparse.Namespace) -> OnnxRuntimeOptions:
        tensorrt: TensorRTOptions = replace(
            base.tensorrt,
            is_fp16_enabled=base.tensorrt.is_fp16_enabled
            if namespace.tensorrt_fp16 is None
            else namespace.tensorrt_fp16,
            engine_cache_directory=base.tensorrt.engine_cache_directory
            if namespace.tensorrt_engine_cache is None
            else str(namespace.tensorrt_engine_cache),
        )
        accelerator: OnnxAccelerator = (
            base.accelerator if namespace.onnx_accelerator is None else namespace.onnx_accelerator
        )
        return replace(base, accelerator=accelerator, tensorrt=tensorrt)

    @classmethod
    def _aggregation(cls, parser: argparse.ArgumentParser, specifications: list[str]) -> PromptAggregation:
        if specifications == [cls.NO_AGGREGATION]:
            return PromptAggregation(())
        steps: list[AggregationStep] = []
        for specification in specifications:
            parts: list[str] = specification.split(cls.STEP_SEPARATOR)
            if len(parts) != 3:
                parser.error(f"--aggregation steps must be unit:timing:method. got {specification}")
            unit, timing, method = parts
            steps.append(AggregationStep(AggregationUnit(unit), AggregationTiming(timing), AggregationMethod(method)))
        return PromptAggregation(tuple(steps))

    @staticmethod
    def _format(path: str, classifications: Sequence[Classification], output_format: OutputFormat) -> str:
        records: list[ClassificationRecord] = [classification.to_record() for classification in classifications]
        match output_format:
            case OutputFormat.JSON_LINES:
                return json.dumps({"image": path, "classifications": records}) + "\n"
            case OutputFormat.TEXT:
                lines: list[str] = [f"{path}:"]
                for record in records:
                    matched_query: str = record["matched_query_text"] or ""
                    if record["matched_query_reference_count"] is not None:
                        matched_query = f"<{record['matched_query_reference_count']} reference images>"
                    lines.append(
                        f"  {record['class_name']:20s} {matched_query:20s} "
                        + f"score {record['score']:.3f}  logit {record['logit']:.2f}"
                    )
                return "\n".join(lines) + "\n"
