from abc import ABC

from genie_flow_invoker import GenieInvoker
from genie_flow_invoker.codec import JsonInputDecoder, JsonOutputEncoder
from genie_flow_invoker.utils import get_config_value

from loguru import logger
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient


class AbstractAzureAISearchInvoker(
    GenieInvoker,
    JsonInputDecoder,
    JsonOutputEncoder,
    ABC,
):

    def __init__(
            self,
            search_client: SearchClient,
    ):
        """
        Instantiate a new AI Search Involer. It needs an Azure AI Search Client.
        :param search_client: the Azure AI Search Client
        """
        super().__init__()
        self._search_client = search_client

    @classmethod
    def from_config(cls, config: dict):
        """
        Create a new AI Search Invoker instance from a configuration dictionary. The
        dictionary should contain the following keys:
        - service_endpoint: the endpoint of the AI Search Service. Can also be set using
          the environment variable AZURE_SEARCH_SERVICE_ENDPOINT
        - index_name: the name of the AI Search Index. Can also be set using
          environment variable AZURE_INDEX_NAME
        - api_key: the key to be used to access the AI Search Service. Can also be set
          using environment variable AZURE_SEARCH_API_KEY

        :param config: the dictionary obtained from the configuration file `meta.yaml`
        :return: a new instance of the AI Search Invoker
        """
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
            endpoint=service_endpoint,
            index_name=index_name,
            credential=credential,
        )
        return cls(client)


class AzureAISearchInvoker(AbstractAzureAISearchInvoker):

    def invoke(self, content: str) -> str:
        """
        The invocation of the Azure AI Search. Input is either the content to be searched
        or a JSON with parameters to be used in the search request.

        This method returns a JSON representation of the results obtained.

        :param content: a string representing either the search text or a JSON representation
            of the parameters to be passed.
        :return: a JSON representation of the results obtained
        """
        try:
            params = self._decode_input(content)
        except ValueError:
            params = dict(search_text=content)

        logger.debug("Calling Azure AI Search with params {}", str(params))
        result = self._search_client.search(**params)

        return self._encode_output(result)


class AzureAILuceneSearchInvoker(AbstractAzureAISearchInvoker):

    def invoke(self, content: str) -> str:
        """
        This invokes a full Lucene search using the content parameter as the search
        definition.

        Returns a JSON representation of the results obtained.

        :param content: the Lucene search definition
        :return: a JSON representation of the results obtained
        """
        result = self._search_client.search(
            search_text=content,
            query_type="full",
        )
        return self._encode_output(result)


class AzureAISemanticSearchInvoker(AbstractAzureAISearchInvoker):

    def invoke(self, content: str) -> str:
        """
        Conducts a semantic search using the content parameter as the text to search.

        :param content: the text to search semantically
        :return: a JSON representation of the results obtained
        """
        result = self._search_client.search(
            search_text=content,
            query_type="semantic",
        )
        return self._encode_output(result)
