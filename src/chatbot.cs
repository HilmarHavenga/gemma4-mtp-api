#:property JsonSerializerIsReflectionEnabledByDefault=true
#:package Microsoft.SemanticKernel.Connectors.OpenAI@*
#:package Microsoft.SemanticKernel.Agents.Core@*
#:package Microsoft.SemanticKernel.Core@*

using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.ChatCompletion;
using Microsoft.SemanticKernel.Agents;

PromptExecutionSettings noToolExecutionSettings = new()
{
    FunctionChoiceBehavior = FunctionChoiceBehavior.None()
};
IKernelBuilder builder = Kernel.CreateBuilder().AddOpenAIChatCompletion(
    modelId: "google/gemma-4-E4B-it",
    endpoint: new Uri("http://localhost:4000/v1"),
    apiKey: "local-key"
);
Kernel kernel = builder.Build();
ChatCompletionAgent mainAgent = new()
{
    Instructions = "You are a chatbot",
    Arguments = new(noToolExecutionSettings),
    Kernel = kernel
};
ChatHistory _chatHistory = [];
const string USER_CHAT_LABEL = "[User]: ";


Console.WriteLine("Chat to your AI agent (type /exit to quit)");
Console.Write(USER_CHAT_LABEL);
string input = RemoveUserChatLabel(Console.ReadLine());

while(!string.IsNullOrWhiteSpace(input) && input != "/exit")
{
    string agentResponse = await Chat(input);
    Console.WriteLine($"[Agent]: {agentResponse}");
    Console.Write(USER_CHAT_LABEL);
    input = RemoveUserChatLabel(Console.ReadLine());
}

string RemoveUserChatLabel(string? input)
{
    if (string.IsNullOrWhiteSpace(input))
        return string.Empty;

    return input.Replace(USER_CHAT_LABEL, "");
}

async Task<string> Chat(string message)
{
    List<string> responseMessage = [];
    _chatHistory.AddUserMessage(message);

    await foreach (var response in mainAgent.InvokeAsync(_chatHistory))
    {
        if (response.Message.Content is not null)
        {
            var agentResponseMessage = response.Message.Content;
            responseMessage.Add(agentResponseMessage);
            _chatHistory.AddAssistantMessage(agentResponseMessage);
        }
    }

    return string.Join(" ", responseMessage);
}