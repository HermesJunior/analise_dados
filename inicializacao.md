0. Instalar o PostgreSQL pelo site oficial (<https://www.postgresql.org/download/>) usando GUI

    **Siga as instruções do instalador para concluir a instalação do PostgreSQL.**
    **Manter a porta padrão `5432` e use a senha `123`**
    **Após a instalação, verifique se o PostgreSQL foi instalado corretamente executando o comando `psql --version` no terminal ou prompt de comando.**

1. clonar o repositório (<https://github.com/jasenovski/analise_dados.git>)

2. instalar as dependências

   **Comando para instalar o uv Windows (Powershell)**

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   **Comando para instalar o uv MAC (Terminal)**

   ```bash
   curl -s https://astral.sh/uv/install.sh | bash
   ```

   **Ao final instalar as dependências do projeto usando o uv (MAC e Windows)**

   ```bash
   uv sync
   ```

3. Comando para usar o arquivo `.dump` para restaurar o banco de dados

   **Antes de dar o comando pg_restore abaixo certifique-se de que o banco de dados de destino já exista e que você tenha as permissões necessárias para restaurá-lo.**

    **Caso o banco de dados não exista, você pode criá-lo com o comando:**

   ```bash
   createdb -h localhost -U postgres db_analise_dados
   ```

   **Após criar o banco de dados, você pode usar o arquivo `.dump` usando o comando abaixo:**

   ```bash
   pg_restore -h localhost -U postgres -d db_analise_dados --clean --if-exists --no-owner --no-privileges db_analise_dados.dump
   ```

   **Para criar um novo dump do banco de dados, use o comando abaixo:**

    ```bash
   pg_dump -h localhost -U postgres -d db_analise_dados -F c -f db_analise_dados.dump
   ```

4. Criar os arquivos de configuração necessários para o projeto, como `.env` ou outros arquivos de configuração específicos que o projeto possa requerer.

   **Conteúdo do arquivo `db.env`**

   ```env
   DB_HOST=localhost
   DB_USER=postgres
   DB_NAME=db_analise_dados
   DB_PASSWORD=sua_senha
   DB_PORT=5432
   ```
   **Conteúdo do arquivo `ai.env`**

   ```env
   AI_API_KEY=sua_chave_api
   ```