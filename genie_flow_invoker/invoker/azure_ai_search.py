from genie_flow_invoker import GenieInvoker
from genie_flow_invoker.codec import JsonInputDecoder, JsonOutputEncoder
from genie_flow_invoker.utils import get_config_value

from loguru import logger
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient


class AzureAISearchInvoker(
    GenieInvoker,
    JsonInputDecoder,
    JsonOutputEncoder,
):

    def __init__(
            self,
            search_client: SearchClient,
    ):
        super().__init__()
        self._search_client = search_client

    @classmethod
    def from_config(cls, config: dict):
        service_endpoint = get_config_value(
            config,
            "AZURE_SEARCH_SERVICE_ENDPOINT",
            "service_endpoint",
            "Search Service Endpoint",
        )
        index_name = get_config_value(
            config,
            "AZURE_SEARCH_INDEX_NAME",
            "index_name",
            "Search Index Name",
        )
        key = get_config_value(
            config,
            "AZURE_SEARCH_API_KEY",
            "api_key",
            "Search API Key",
        )
        credential = AzureKeyCredential(key)
        client = SearchClient(
            service_endpoint=service_endpoint,
            index_name=index_name,
            credential=credential,
        )
        return cls(client)


    def invoke(self, content: str) -> str:
        try:
            params = self._decode_input(content)
        except ValueError:
            params = dict(search_text=content)

        logger.debug("Calling Azure AI Search with params {}", str(params))
        result = self._search_client.search(**params)

        return self._encode_output(result)
