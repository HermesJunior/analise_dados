## Páginas de usuários

O menu dos administradores tem três páginas independentes: **Criar usuário**,
**Listar usuários** e **Deletar usuário**. A lógica compartilhada fica em
`funcoes/usuarios.py`; `db/db.py` permanece inalterado.

## Processamento de documentos

O botão **Limpar arquivos selecionados**, à direita de **Extrair e adicionar
notas**, esvazia somente o campo de envio, preservando a autorização e a tabela
selecionada. Ele fica desabilitado durante o processamento.

Ao extrair notas fiscais de PDFs ou imagens, o botão **Cancelar processamento**
interrompe o lote e descarta o resultado pendente. As notas já adicionadas à
tabela são mantidas. Uma requisição já enviada ao Google Gemini pode continuar
e gerar custos, mesmo após o cancelamento. Sair da conta também cancela o lote.

Após cancelar pelo botão, **Baixar ZIP dos documentos não processados** permite
baixar os PDFs e imagens ainda não adicionados à tabela, incluindo o documento
em processamento e os que falharam. O ZIP preserva o conteúdo original e usa
prefixos numéricos nos nomes para evitar colisões entre arquivos de mesmo nome.
Documentos já inseridos com sucesso não são incluídos.

Quando todos os documentos são inseridos com sucesso no PostgreSQL, o formulário
de envio limpa os arquivos selecionados e a autorização, e exibe uma mensagem de
conclusão bem-sucedida. Em caso de erro ou cancelamento, os preenchimentos são
mantidos.