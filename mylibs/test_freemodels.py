import unittest
from unittest.mock import MagicMock, patch
import requests
import subprocess

from mylibs.freemodels import FreeModel


class TestFreeModel(unittest.TestCase):

    def setUp(self):
        self.free_model = FreeModel()

    @patch("mylibs.freemodels.Config.GEMINI_API_KEY", "test-gemini-key")
    @patch("mylibs.freemodels.ChatGoogleGenerativeAI")
    def test_get_google_model_uses_default(self, mock_google):
        mock_google.return_value = MagicMock()

        result = self.free_model.getGoogleModel("none")

        mock_google.assert_called_once_with(
            model="gemini-3.1-flash-lite",
            model_kwargs={"GOOGLE_API_KEY ": "test-gemini-key"},
        )
        self.assertIs(result, mock_google.return_value)

    @patch("mylibs.freemodels.Config.OPENAI_API_KEY", "test-openai-key")
    @patch("mylibs.freemodels.ChatOpenAI")
    def test_get_openai_model_uses_custom_name(self, mock_openai):
        mock_openai.return_value = MagicMock()

        result = self.free_model.getOpenAIModel("custom-model")

        mock_openai.assert_called_once_with(
            model="custom-model",
            openai_api_key="test-openai-key",
        )
        self.assertIs(result, mock_openai.return_value)

    @patch("mylibs.freemodels.Config.HF_API_KEY", "test-hf-key")
    @patch("mylibs.freemodels.ChatHuggingFace")
    @patch("mylibs.freemodels.HuggingFaceEndpoint")
    def test_get_huggingface_model(self, mock_endpoint, mock_chat):
        endpoint = MagicMock()
        mock_endpoint.return_value = endpoint
        mock_chat.return_value = MagicMock()

        result = self.free_model.getHuggingFaceModel("owner/model")

        mock_endpoint.assert_called_once_with(
            repo_id="owner/model",
            temperature=0.1,
            huggingfacehub_api_token="test-hf-key",
        )
        mock_chat.assert_called_once_with(llm=endpoint)
        self.assertIs(result, mock_chat.return_value)

    def test_get_model_routes_provider_case_insensitively(self):
        with patch.object(self.free_model, "getOpenAIModel", return_value="openai") as get_openai:
            result = self.free_model.getModel("OPENAI", "custom-model")

        get_openai.assert_called_once_with("custom-model")
        self.assertEqual(result, "openai")

    def test_get_model_rejects_unknown_provider(self):
        with self.assertRaisesRegex(Exception, "model not found"):
            self.free_model.getModel("unknown")

    @patch("mylibs.freemodels.ollama.pull")
    @patch("mylibs.freemodels.ChatOllama")
    def test_get_chat_ollama(self, mock_chat, mock_pull):
        self.free_model.ensure_ollama_server = MagicMock()
        mock_chat.return_value = MagicMock()

        result = self.free_model.getChatOllama("qwen")

        self.free_model.ensure_ollama_server.assert_called_once_with()
        mock_pull.assert_called_once_with("qwen")
        mock_chat.assert_called_once_with(model="qwen")
        self.assertIs(result, mock_chat.return_value)

    @patch("mylibs.freemodels.ollama.pull")
    @patch("mylibs.freemodels.OllamaLLM")
    def test_get_ollama_model_uses_default(self, mock_llm, mock_pull):
        self.free_model.ensure_ollama_server = MagicMock()
        mock_llm.return_value = MagicMock()

        result = self.free_model.getOllamaModel("none")

        mock_pull.assert_called_once_with("llama3.2")
        mock_llm.assert_called_once_with(model="llama3.2")
        self.assertIs(result, mock_llm.return_value)

    @patch("mylibs.freemodels.requests.get")
    @patch("mylibs.freemodels.shutil.which", return_value="/usr/bin/ollama")
    def test_ensure_ollama_server_running(self, mock_which, mock_get):
        mock_get.return_value = MagicMock()

        self.free_model.ensure_ollama_server()

        mock_get.assert_called_once_with(self.free_model.OLLAMA_URL, timeout=2)

    @patch("mylibs.freemodels.requests.get")
    @patch("mylibs.freemodels.subprocess.Popen")
    @patch("mylibs.freemodels.shutil.which", return_value="/usr/bin/ollama")
    @patch("mylibs.freemodels.time.sleep")
    def test_ensure_ollama_server_starts_server(
        self, mock_sleep, mock_which, mock_popen, mock_get
    ):
        mock_get.side_effect = [requests.exceptions.ConnectionError(), MagicMock()]

        self.free_model.ensure_ollama_server()

        mock_popen.assert_called_once_with(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )


if __name__ == "__main__":
    unittest.main()
